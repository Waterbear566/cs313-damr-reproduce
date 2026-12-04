"""E5: độ bền của DAMR khi tập test bị thêm nhiễu Gaussian (Hình 5 của bài báo, mục 4.6).

Không train lại. Với mỗi checkpoint DAMR (E2 bản full, E4 bản wo_MSASB, bản single_scale):
  1. Dựng lại mô hình từ `args` lưu trong checkpoint, nạp trọng số.
  2. Dựng lại đúng phần train/validation như lúc train (random.seed(seed) trước khi nạp dữ liệu, giống main.py).
  3. Lấy đặc trưng tập train làm ngân hàng kNN, lấy mẫu 10% MỘT LẦN bằng --score_seed, dùng chung cho mọi mức nhiễu.
     (Code gốc lấy mẫu bằng np.random mỗi lần chấm, nên chấm lại sẽ lệch nhẹ; xem docs/code_vs_paper.md.)
  4. Với mỗi sigma: test_noisy = test_chuẩn_hóa + sigma * Z, Z ~ N(0, 1) cùng một mảng cho mọi sigma
     (sinh một lần bằng --noise_seed, trên cả chuỗi test trước khi cắt cửa sổ, nên các cửa sổ chồng nhau
     thấy cùng một nhiễu). Nhiễu cộng SAU StandardScaler, tức sigma tính theo đơn vị độ lệch chuẩn của train.
  5. Ngưỡng F1 lấy từ điểm validation SẠCH (ngưỡng đặt lúc triển khai, dữ liệu nhiễu đến sau).

sigma = 0 được chấm lại bằng cùng ngân hàng kNN nên so sánh giữa các mức nhiễu không lẫn sai khác do lấy mẫu.
Script in thêm AUROC của điểm đã lưu lúc train (scores/epoch_XXX.npy) để đối chiếu với sigma = 0.

Cách dùng (chạy từ gốc repo, sau khi giải nén checkpoint từ Drive vào checkpoints/):
  python scripts/run_e5.py --runs checkpoints/E2/PSM_seed_16 checkpoints/E2/PSM_seed_17 checkpoints/E2/PSM_seed_18 \
      --device cuda:0
  python scripts/run_e5.py --runs checkpoints/E4/PSM_wo_MSASB_seed_1{6,7,8} --device cuda:0

Kết quả:
  results/E5/E5_noise.csv                 một dòng cho mỗi (checkpoint, sigma), schema chung, cột noise = sigma
                                       (--ckpt best ghi vào results/E5/E5_noise_best.csv)
  checkpoints/E5/DAMR/<run>_<ckpt>/scores/  điểm test từng mức nhiễu (epoch_XXX_noise<sigma>.npy), labels, val
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DAMR_DIR = os.path.join(ROOT, "DAMR")
sys.path.insert(0, ROOT)
sys.path.insert(0, DAMR_DIR)

from common.data import TestNoise  # noqa: E402
from common.results import record_epoch  # noqa: E402
from data_loader import get_loader_segment  # noqa: E402
from model import DAMR  # noqa: E402
from utils import get_features, knn_score  # noqa: E402

DEFAULT_NOISE = [0, 0.5, 1, 1.5, 2]  # trục x của Hình 5
CKPT_FILE = {"last": "model_last.pt", "best": "model.pt"}


def build_model(a, n_sensor, device):
    model = DAMR(a["win_size"], a["hidden_dim"], a["dropout_rate"], a["depth"], n_sensor, a["out_channels"],
                 a["num_heads"], a["MSASB"], a["adaptive_filter"], a["input_channels"], a["conv_hidden"],
                 global_filter=a.get("global_filter", True), msasb_heads=a.get("msasb_heads", 6))
    return model.to(device)


@torch.no_grad()
def extract(model, loader, A, device):
    feats, labels = [], []
    for data, y in loader:
        feats.append(get_features(model(data.to(device), A)).cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(feats).contiguous().numpy(), torch.cat(labels).numpy()


def resolve_data_path(saved, override):
    if override:
        return override
    return saved if os.path.isabs(saved) else os.path.normpath(os.path.join(DAMR_DIR, saved))


def run_one(run_dir, opt, device):
    ckpt_path = os.path.join(run_dir, "saved_models", CKPT_FILE[opt.ckpt])
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "args" not in ck:
        raise SystemExit(f"{ckpt_path}: checkpoint không có 'args' (không chạy với --log_extra=True)")
    a = ck["args"]
    dataset, seed, variant, epoch = a["dataset"], a["seed"], a.get("variant", "full"), int(ck["epoch"])
    data_path = resolve_data_path(a["data_path"], opt.data_path)
    print(f"\n=== {os.path.basename(run_dir)} | {opt.ckpt} (epoch {epoch}) | {dataset} {variant} seed {seed} ===")

    # Phần train/validation: get_loader_segment gọi random.randrange một lần, main.py đặt random.seed(seed) ngay trước.
    random.seed(seed)
    train_loader, val_loader, n_sensor = get_loader_segment(
        data_path, batch_size=a["batch_size"], win_size=a["win_size"], step=a["step"], mode="train", dataset=dataset)
    test_loader = get_loader_segment(
        data_path, batch_size=a["batch_size"], win_size=a["win_size"], step=a["step"], mode="test", dataset=dataset)
    test_ds = test_loader.dataset

    model = build_model(a, n_sensor, device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    A = ck["A"].to(device)

    # Ngân hàng kNN: không xáo trộn để kết quả chấm lại tái lập được; lấy mẫu 10% một lần.
    # Lưu ý: MSASB lấy median năng lượng phổ theo các mẫu trong batch (model.py, create_adaptive_high_freq_mask),
    # nên đặc trưng của một cửa sổ phụ thuộc các cửa sổ cùng batch. Lúc train, ngân hàng lấy từ train_loader
    # (shuffle=True, drop_last=True), nên sigma = 0 ở đây lệch điểm lưu lúc train vì CẢ lấy mẫu 10% LẪN thành phần
    # batch khác nhau. So sánh giữa các sigma không bị ảnh hưởng vì mọi sigma dùng chung ngân hàng và cùng cách chia batch.
    mk = lambda ds: torch.utils.data.DataLoader(ds, batch_size=a["batch_size"], shuffle=False)
    bank, _ = extract(model, mk(train_loader.dataset), A, device)
    keep = max(1, int(len(bank) * 0.1))
    bank = bank[np.random.RandomState(opt.score_seed).choice(len(bank), keep, replace=False)]
    val_feats, _ = extract(model, mk(val_loader.dataset), A, device)
    val_scores = knn_score(bank, val_feats)

    noise = TestNoise(test_ds, opt.noise_seed)  # cùng mảng nhiễu với scripts/run_e5_baselines.py
    out_dir = os.path.join(opt.out_dir, "DAMR", f"{os.path.basename(os.path.normpath(run_dir))}_{opt.ckpt}")
    rows = []
    try:
        for sigma in opt.noise:
            t0 = time.time()
            noise.set(sigma)
            feats, labels = extract(model, test_loader, A, device)
            scores = knn_score(bank, feats)
            m = record_epoch(out_dir, opt.results_csv, model="DAMR", variant=variant, dataset=dataset, seed=seed,
                             epoch=epoch, test_scores=scores, test_labels=labels, val_scores=val_scores,
                             runtime_s=time.time() - t0, noise=sigma)
            rows.append({"noise": sigma, **m})
            print(f"  sigma={sigma:<4} AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} "
                  f"F1={m['f1']:.4f} flagged={m['flagged_rate']:.4f}")
    finally:
        noise.reset()

    stored = os.path.join(run_dir, "scores", f"epoch_{epoch:03d}.npy")
    stored_labels = os.path.join(run_dir, "scores", "labels.npy")
    if os.path.exists(stored) and os.path.exists(stored_labels):
        from sklearn.metrics import roc_auc_score
        s_auc = roc_auc_score(np.load(stored_labels), np.load(stored))
        clean = [r for r in rows if r["noise"] == 0]
        diff = f", sigma=0 chấm lại lệch {clean[0]['auroc'] - s_auc:+.4f}" if clean else ""
        print(f"  AUROC điểm lưu lúc train (epoch {epoch}): {s_auc:.4f}{diff}")

    with open(os.path.join(out_dir, "e5_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": os.path.relpath(ckpt_path, ROOT), "ckpt": opt.ckpt, "epoch": epoch,
                   "noise_levels": opt.noise, "noise_seed": opt.noise_seed, "score_seed": opt.score_seed,
                   "noise_space": "sau StandardScaler (đơn vị = std của train)",
                   "threshold": "P99 điểm validation sạch", "results": rows}, f, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="Thư mục run, vd. checkpoints/E2/PSM_seed_16")
    p.add_argument("--ckpt", choices=list(CKPT_FILE), default="last",
                   help="last = epoch cuối (quy ước của nhóm), best = epoch code gốc chọn theo AUROC test")
    p.add_argument("--noise", type=float, nargs="+", default=DEFAULT_NOISE, help="Các mức sigma")
    p.add_argument("--noise_seed", type=int, default=0)
    p.add_argument("--score_seed", type=int, default=0, help="Seed lấy mẫu 10%% ngân hàng kNN")
    p.add_argument("--data_path", default="", help="Ghi đè data_path lưu trong checkpoint")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_csv", default="",
                   help="Mặc định results/E5/E5_noise.csv (--ckpt last) hoặc results/E5/E5_noise_best.csv (--ckpt best)")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "checkpoints", "E5"))
    opt = p.parse_args()
    opt.noise = [int(s) if float(s).is_integer() else s for s in opt.noise]  # tên file _noise1 thay vì _noise1.0
    if not opt.results_csv:  # best và last tách file: mỗi (run, sigma) chỉ một dòng, summarize_e5 không phải chọn epoch
        name = "E5_noise.csv" if opt.ckpt == "last" else "E5_noise_best.csv"
        opt.results_csv = os.path.join(ROOT, "results", "E5", name)

    device = torch.device(opt.device)
    for run_dir in opt.runs:
        run_one(run_dir, opt, device)


if __name__ == "__main__":
    main()
