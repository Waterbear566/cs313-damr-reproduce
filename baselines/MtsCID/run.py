"""E3b runner using the model implementation under _original_source.

Run from repository root. The DAMR data/metric protocol is retained:
60-step windows, stride 10, 20% validation, validation-only P99 threshold,
window-level metrics and no point adjustment.
"""
import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data import load_split
from common.results import record_epoch

E3B_OFFICIAL_ADAPTER = True  # runner imports architecture/objectives from _original_source

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parse_common(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", required=True, choices=["PSM", "MSL", "SMD"])
    p.add_argument("--data_path", required=True)
    p.add_argument("--seed", type=int, default=16)
    p.add_argument("--device", default="cuda:0")  # [E3b] tự lùi về cpu nếu không có GPU
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--exp", default="E3")  # [E3b] theo quy ước results/E3/E3_<Tên>.csv, checkpoints/E3/
    p.add_argument("--variant", default="official_source_adapted")
    p.add_argument("--d_model", type=int, default=256)
    return p

def setup(args, model_name):
    set_seed(args.seed)
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    split = load_split(args.dataset, args.data_path, seed=args.seed)
    kw = dict(batch_size=args.batch_size, num_workers=0, pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(split.train, shuffle=True, **kw)
    val_loader = DataLoader(split.val, shuffle=False, **kw)
    test_loader = DataLoader(split.test, shuffle=False, **kw)
    run_dir = ROOT / "checkpoints" / args.exp / model_name / f"{args.dataset}_seed_{args.seed}"
    csv_path = ROOT / "results" / args.exp / f"{args.exp}_{model_name}.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if any(r.get("model") == model_name and r.get("dataset") == args.dataset and r.get("seed") == str(args.seed) for r in rows):
            raise RuntimeError(f"Run da ton tai: {model_name}/{args.dataset}/seed {args.seed}. Sao luu va don dong cu truoc khi chay lai.")
    print(f"[DATA] {args.dataset}: sensors={split.n_sensor}, train={len(split.train)}, val={len(split.val)}, test={len(split.test)}")
    print(f"[DEVICE] {device}")
    return device, split, train_loader, val_loader, test_loader, run_dir, csv_path

def to_tc(x, device):
    # common.data yields (B, C, T); official models expect (B, T, C).
    return x.to(device=device, dtype=torch.float32).transpose(1, 2).contiguous()

def infer_scores(model, loader, score_fn, device):
    model.eval()
    chunks = []
    with torch.no_grad():
        for x, _ in loader:
            scores = score_fn(model, to_tc(x, device))
            scores = scores.detach().float().cpu().numpy()
            if scores.ndim > 1:
                scores = scores.reshape(scores.shape[0], -1).mean(axis=1)
            chunks.append(scores.reshape(-1))
    if not chunks:
        raise RuntimeError("Empty evaluation loader")
    result = np.concatenate(chunks).astype(np.float64)
    if not np.isfinite(result).all():
        raise RuntimeError("NaN/Inf anomaly scores")
    return result

def save_epoch(model, optimizer, run_dir, epoch, args, split):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch, "args": vars(args),
        "dataset": args.dataset, "seed": args.seed,
        "n_sensor": split.n_sensor,
    }, run_dir / "model_last.pt")


MODEL_NAME = "MtsCID"


def import_upstream():
    """Nạp code gốc trong _original_source; trả về (TransformerVar, EntropyLoss, GatheringLoss, PolynomialDecayLR)."""
    # MtsCID's upstream imports assume the original project root is on sys.path.
    source_root = Path(__file__).resolve().parent / "_original_source"
    if not source_root.is_dir():
        raise FileNotFoundError(f"Missing original source folder: {source_root}")
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    # `model/` của MtsCID là namespace package (không có __init__.py), nên một module thường tên model.py ở bất kỳ
    # đâu trên sys.path đều thắng nó. common.data chèn DAMR/ (có model.py, utils.py) vào sys.path, vì vậy khi import
    # tạm bỏ mọi thư mục chứa model.py/utils.py rồi trả lại nguyên sys.path.
    cached = sys.modules.get("model")
    if cached is not None and str(source_root / "model") not in list(getattr(cached, "__path__", [])):
        raise ImportError(f"Module 'model' đã được nạp từ {getattr(cached, '__file__', cached)}; "
                          "nạp MtsCID trước code DAMR.")
    saved_path = list(sys.path)
    sys.path[:] = [p for p in sys.path if p == str(source_root) or not any(
        os.path.isfile(os.path.join(p or ".", f)) for f in ("model.py", "utils.py"))]
    # Transformer.py imports this plotting helper, but it is not used in forward().
    # Some source archives omit dataplot.py; provide a no-op import shim only.
    import types
    if "utils.dataplot" not in sys.modules:
        shim = types.ModuleType("utils.dataplot")
        shim.plot_time_series_comparison = lambda *a, **k: None
        sys.modules["utils.dataplot"] = shim
    try:
        from model.Transformer import TransformerVar
        from model.loss_functions import EntropyLoss, GatheringLoss
        from model.lr import PolynomialDecayLR
    finally:
        sys.path[:] = saved_path
    return TransformerVar, EntropyLoss, GatheringLoss, PolynomialDecayLR


def build_model(args, n_sensor, device):
    """Dựng TransformerVar từ args (dùng cho train và cho E5 nạp lại checkpoint)."""
    TransformerVar = import_upstream()[0]
    # Values below mirror the upstream main.py defaults (match_dimension='first',
    # d_model = input_c như test.sh). Window length và device theo protocol DAMR.
    config = {
        "branches_group_embedding": "False_False",
        "branch1_match_dimension": "first",
        "branch2_match_dimension": "first",
        "input_c": n_sensor, "output_c": n_sensor,
        "d_model": args.d_model, "win_size": 60, "encoder_layers": 1,
        "branch1_networks": ["fc_linear", "intra_fc_transformer", "multiscale_ts_attention"],
        "branch2_networks": ["multiscale_conv1d", "inter_fc_transformer"],
        "multiscale_kernel_size": [5],
        "embedding_init": "normal", "device": device,
        "memory_guided": "sinusoid", "temperature": args.temperature_mem,
        "decoder_networks": ["linear"], "decoder_layers": 1,
        "decoder_group_embedding": "False", "alpha": args.alpha,
        "peak_lr": args.peak_lr, "end_lr": args.end_lr,
        "weight_decay": args.weight_decay, "warmup_epoch": 0,
        "num_epochs": args.epochs, "batch_size": args.batch_size,
    }
    return TransformerVar(config).to(device)


def make_score_fn(args):
    """Điểm bất thường theo từng bước thời gian (B x L), như solver.test() gốc."""
    GatheringLoss = import_upstream()[2]
    gathering_loss = GatheringLoss(reduction="none", memto_framework=True)

    def score_fn(model_, x):
        result = model_(x, mode="test")
        rec = torch.nn.functional.mse_loss(x, result["out"], reduction="none")  # B x L x C
        # [E3b] Giống solver.test() gốc: latent_score = softmax(gathering / T, dim=-1),
        # rồi harmonic_loss_compute(rec, latent, 'normal_mean') = rec.mean(-1) * latent.
        latent = torch.softmax(gathering_loss(result["queries"], result["mem"]) / args.temperature_mem, dim=-1)  # B x L
        return rec.mean(dim=-1) * latent
    return score_fn


def main():
    parser = parse_common("MtsCID official-source adapter")
    parser.add_argument("--peak_lr", type=float, default=2e-3)
    parser.add_argument("--end_lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--temperature_mem", type=float, default=0.1)
    # [E3b] test.sh gốc đặt d_model = số sensor (PSM 25, MSL 55, SMD 38).
    parser.set_defaults(d_model=None, epochs=None, batch_size=None)
    args = parser.parse_args()
    # [E3b] main.py gốc (ilwoof/MtsCID@5f94a7e): 20 epoch, batch 64; test.sh không đổi hai giá trị này.
    PRESET = {ds: dict(epochs=20, batch_size=64) for ds in ("PSM", "MSL", "SMD")}
    for _k, _v in PRESET[args.dataset].items():
        if getattr(args, _k) is None:
            setattr(args, _k, _v)
    print(f"[CONFIG] " + " ".join(f"{_k}={getattr(args, _k)}" for _k in PRESET[args.dataset]), flush=True)
    _, EntropyLoss, _, PolynomialDecayLR = import_upstream()

    device, split, train_loader, val_loader, test_loader, run_dir, csv_path = setup(args, MODEL_NAME)
    if args.d_model is None:
        args.d_model = split.n_sensor
    model = build_model(args, split.n_sensor, device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.peak_lr, weight_decay=args.weight_decay
    )
    # [E3b] Giống solver.model_init() gốc: tot_updates = num_epochs * batch_size, và solver gốc
    # KHÔNG gọi scheduler.step() nên lr giữ ở giá trị khởi tạo (~peak_lr) suốt quá trình train.
    scheduler = PolynomialDecayLR(
        optimizer, warmup_updates=0, tot_updates=args.epochs * args.batch_size,
        lr=args.peak_lr, end_lr=args.end_lr, power=1.0
    )
    entropy_loss = EntropyLoss()
    score_fn = make_score_fn(args)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, _ in train_loader:
            x = to_tc(x, device)
            optimizer.zero_grad(set_to_none=True)
            result = model(x)
            rec_loss = torch.nn.functional.mse_loss(result["out"], x)
            attn = result["attn"]
            attn_loss = torch.zeros_like(rec_loss) if attn is None else entropy_loss(attn) * args.alpha
            loss = rec_loss + attn_loss
            if not torch.isfinite(loss):
                raise RuntimeError("MtsCID loss is NaN/Inf")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_scores = infer_scores(model, val_loader, score_fn, device)
        test_scores = infer_scores(model, test_loader, score_fn, device)
        m = record_epoch(str(run_dir), str(csv_path), model=MODEL_NAME, variant=args.variant,
                         dataset=args.dataset, seed=args.seed, epoch=epoch,
                         test_scores=test_scores, test_labels=split.test_labels,
                         val_scores=val_scores, runtime_s=time.time()-t0)
        save_epoch(model, optimizer, run_dir, epoch, args, split)
        print(f"[{MODEL_NAME}] epoch={epoch}/{args.epochs} loss={np.mean(losses):.10f} AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} F1={m['f1']:.4f}", flush=True)
    print("[DONE]", run_dir)

if __name__ == "__main__":
    main()
