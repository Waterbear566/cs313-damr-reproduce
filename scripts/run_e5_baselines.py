"""E5 cho baseline: chấm lại checkpoint epoch cuối của E3 trên tập test có nhiễu Gaussian (Hình 5 bài báo).

Hình 5 so DAMR với MtsCID, MTGFlow, Anomaly Transformer. Script này không train lại; mỗi model dùng đúng hàm
chấm điểm của runner E3 (`baselines/<Model>/run.py`, riêng MTGFlow là `-model.test(x)` như notebook E3a).
Nhiễu lấy từ common.data.TestNoise: cùng noise_seed thì cùng một mảng nhiễu với DAMR (scripts/run_e5.py).
Ngưỡng F1 = P99 điểm validation sạch.

Checkpoint cần có (giải nén từ Drive chung vào gốc repo):
  AnomalyTransformer, MtsCID: checkpoints/E3/<Model>/PSM_seed_<s>/model_last.pt   (E3b_checkpoints_36_runs.zip)
  MTGFlow:                    checkpoints/E3/MTGFlow/MTGFlow_PSM_seed<s>_<thời điểm>/checkpoint_last.pt
                              (E3a_checkpoints_45_runs.zip); code model ở baselines/MTGFlow/source/

Cách dùng (từ gốc repo):
  python scripts/run_e5_baselines.py --models AnomalyTransformer MtsCID MTGFlow --dataset PSM --device cuda:0
"""
import argparse
import csv
import glob
import importlib
import json
import os
import sys
import time
import types
from argparse import Namespace

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from common.data import SEEDS, TestNoise, load_split  # noqa: E402
from common.results import record_epoch  # noqa: E402

DEFAULT_NOISE = [0, 0.5, 1, 1.5, 2]
DATA_DIRS = {"PSM": "DAMR/data/psm", "MSL": "DAMR/data/msl", "SMD": "DAMR/data/smd"}


# ---------- Mỗi model: tìm checkpoint, dựng model, trả về hàm chấm điểm (Dataset -> điểm mỗi cửa sổ) ----------

def find_ckpt(model, dataset, seed):
    if model == "MTGFlow":
        hits = sorted(glob.glob(os.path.join(ROOT, "checkpoints", "E3", "MTGFlow",
                                             f"MTGFlow_{dataset}_seed{seed}_*", "checkpoint_last.pt")))
        if len(hits) > 1:
            raise SystemExit(f"Có {len(hits)} lượt MTGFlow {dataset} seed {seed}; xem manifest_E3a.csv rồi xóa bớt.")
    else:
        hits = glob.glob(os.path.join(ROOT, "checkpoints", "E3", model, f"{dataset}_seed_{seed}", "model_last.pt"))
    if not hits:
        raise SystemExit(f"Không thấy checkpoint {model} {dataset} seed {seed} trong checkpoints/E3/ "
                         "(giải nén zip E3a/E3b từ Drive chung vào gốc repo).")
    return hits[0]


def load_anomaly_transformer(path, n_sensor, device):
    from baselines.AnomalyTransformer.model import AnomalyTransformer
    from baselines.AnomalyTransformer.run import anomaly_scores
    ck = torch.load(path, map_location=device, weights_only=False)
    a = Namespace(**ck["args"])
    model = AnomalyTransformer(win_size=60, enc_in=n_sensor, c_out=n_sensor, d_model=a.d_model, n_heads=a.n_heads,
                               e_layers=a.e_layers, d_ff=a.d_ff, dropout=a.dropout, activation="gelu",
                               output_attention=True).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return ck["epoch"], a.variant, lambda ds: anomaly_scores(model, ds, a, device)


def load_mtscid(path, n_sensor, device):
    from baselines.MtsCID import run as mr
    ck = torch.load(path, map_location=device, weights_only=False)
    a = Namespace(**ck["args"])
    model = mr.build_model(a, n_sensor, device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    score_fn = mr.make_score_fn(a)
    return ck["epoch"], a.variant, lambda ds: mr.infer_scores(
        model, DataLoader(ds, batch_size=a.batch_size, shuffle=False), score_fn, device)


def load_mtgflow(path, n_sensor, device):
    # Code MTGFlow (zqhang/MTGFLOW@f8cb9ea, đã vá bỏ import cgitb/turtle, import NF tương đối) ở
    # baselines/MTGFlow/source/: cùng bản E3a dùng cho mọi lượt (lượt PSM trong zip E3a không kèm source/).
    # Nạp làm package riêng giống notebook e3a_NHK_TK1 để không đụng gói `model`/`models` của baseline khác.
    source = os.path.join(ROOT, "baselines", "MTGFlow", "source")
    pkg = "_cs313_mtgflow_e5"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [source]
        mod.__package__ = pkg
        sys.modules[pkg] = mod
    MTGFLOW = importlib.import_module(pkg + ".MTGFLOW").MTGFLOW
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["model_config"]["n_sensor"] != n_sensor:
        raise SystemExit(f"{path}: n_sensor {ck['model_config']['n_sensor']} khác dữ liệu ({n_sensor})")
    model = MTGFLOW(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    bs = ck["run_config"].get("batch_size", 512)

    @torch.no_grad()
    def score(ds):
        out = []
        for x, _ in DataLoader(ds, batch_size=bs, shuffle=False):
            # common.data cho (B, sensor, 60); MTGFlow nhận (B, sensor, 60, 1) như PSMWindowDataset của E3a.
            out.append((-model.test(x.to(device, torch.float32).unsqueeze(-1))).cpu().numpy())
        s = np.concatenate(out).astype(np.float64)
        if not np.isfinite(s).all():
            raise RuntimeError("MTGFlow: điểm có NaN/Inf")
        return s
    return ck["epoch"], "base", score


LOADERS = {"AnomalyTransformer": load_anomaly_transformer, "MtsCID": load_mtscid, "MTGFlow": load_mtgflow}


def e3_last_auroc(model, variant, dataset, seed, epoch):
    """AUROC đã ghi ở E3 cho đúng biến thể và epoch này (để đối chiếu với sigma = 0).

    Lọc theo variant để không so nhầm với biến thể khác cùng epoch (vd. MTGFlow `mtgflow_repo_cnn_no_pretrain`).
    Nếu có nhiều dòng khớp (chạy lại) mà AUROC khác nhau thì không đối chiếu, chỉ cảnh báo.
    """
    path = os.path.join(ROOT, "results", "E3", f"E3_{model}.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8-sig") as f:
        hits = {float(r["auroc"]) for r in csv.DictReader(f)
                if r["dataset"] == dataset and r["seed"] == str(seed) and r["epoch"] == str(epoch)
                and r.get("variant", variant) == variant}
    if len(hits) > 1:
        print(f"  CẢNH BÁO: E3_{model}.csv có {len(hits)} AUROC khác nhau cho {variant}/{dataset}/seed {seed}/"
              f"epoch {epoch}, bỏ qua đối chiếu sigma = 0")
        return None
    return hits.pop() if hits else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(LOADERS), choices=list(LOADERS))
    p.add_argument("--dataset", default="PSM", choices=list(DATA_DIRS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--noise", type=float, nargs="+", default=DEFAULT_NOISE)
    p.add_argument("--noise_seed", type=int, default=0)
    p.add_argument("--data_path", default="")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_csv", default=os.path.join(ROOT, "results", "E5", "E5_noise.csv"))
    p.add_argument("--out_dir", default=os.path.join(ROOT, "checkpoints", "E5"))
    opt = p.parse_args()
    opt.noise = [int(s) if float(s).is_integer() else s for s in opt.noise]
    device = torch.device(opt.device)
    data_path = opt.data_path or os.path.join(ROOT, DATA_DIRS[opt.dataset])

    # Tìm đủ checkpoint TRƯỚC khi chấm: thiếu một cái thì dừng ngay, không để lại dòng dở dang trong CSV.
    ckpts = {(name, seed): find_ckpt(name, opt.dataset, seed) for seed in opt.seeds for name in opt.models}

    for seed in opt.seeds:
        split = load_split(opt.dataset, data_path, seed=seed)
        noise = TestNoise(split.test, opt.noise_seed)
        for name in opt.models:
            path = ckpts[(name, seed)]
            epoch, variant, score = LOADERS[name](path, split.n_sensor, device)
            print(f"\n=== {name} | {opt.dataset} seed {seed} | epoch {epoch} | {os.path.relpath(path, ROOT)} ===")
            val_scores = score(split.val)
            out_dir = os.path.join(opt.out_dir, name, f"{opt.dataset}_seed_{seed}")
            rows = []
            try:
                for sigma in opt.noise:
                    t0 = time.time()
                    noise.set(sigma)
                    m = record_epoch(out_dir, opt.results_csv, model=name, variant=variant, dataset=opt.dataset,
                                     seed=seed, epoch=epoch, test_scores=score(split.test),
                                     test_labels=split.test_labels, val_scores=val_scores,
                                     runtime_s=time.time() - t0, noise=sigma)
                    rows.append({"noise": sigma, **m})
                    print(f"  sigma={sigma:<4} AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} "
                          f"F1={m['f1']:.4f} flagged={m['flagged_rate']:.4f}", flush=True)
            finally:
                noise.reset()
            ref = e3_last_auroc(name, variant, opt.dataset, seed, epoch)
            if ref is not None and rows and rows[0]["noise"] == 0:
                print(f"  AUROC ở E3 (epoch {epoch}): {ref:.4f}, sigma=0 chấm lại lệch {rows[0]['auroc'] - ref:+.4f}")
            with open(os.path.join(out_dir, "e5_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"checkpoint": os.path.relpath(path, ROOT), "epoch": epoch, "noise_levels": opt.noise,
                           "noise_seed": opt.noise_seed, "noise_space": "sau StandardScaler",
                           "threshold": "P99 điểm validation sạch", "e3_auroc": ref, "results": rows},
                          f, ensure_ascii=False, indent=2)
            del score
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
