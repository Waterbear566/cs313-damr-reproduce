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
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--exp", default="E3")  # [E3b] theo quy ước results/E3/E3_<Tên>.csv, checkpoints/E3/
    p.add_argument("--variant", default="official_source_adapted")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--e_layers", type=int, default=3)
    p.add_argument("--temperature", type=float, default=50.0)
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


MODEL_NAME = "DCdetector"

def kl_loss(p, q):
    # Exact KL reduction used by the original DCdetector solver.
    return torch.mean(torch.sum(p * (torch.log(p + 1e-4) - torch.log(q + 1e-4)), dim=-1), dim=1)

def normalized_prior(prior):
    return prior / (prior.sum(dim=-1, keepdim=True) + 1e-12)

def objective(series_list, prior_list):
    s_loss = torch.zeros((), device=series_list[0].device)
    p_loss = torch.zeros((), device=prior_list[0].device)
    for series, prior in zip(series_list, prior_list):
        p = normalized_prior(prior)
        s_loss = s_loss + kl_loss(series, p.detach()).mean() + kl_loss(p.detach(), series).mean()
        p_loss = p_loss + kl_loss(p, series.detach()).mean() + kl_loss(series.detach(), p).mean()
    n = max(1, len(prior_list))
    return s_loss / n, p_loss / n

def score_fn(model, x):
    series, prior = model(x)
    # Keep a scalar per input window. Do NOT softmax over time and average
    # that same dimension: it collapses every sample to an almost constant.
    total = None
    for s, p in zip(series, prior):
        pn = normalized_prior(p)
        symmetric_kl = kl_loss(s, pn) + kl_loss(pn, s)
        per_window = symmetric_kl.reshape(symmetric_kl.shape[0], -1).mean(dim=1)
        total = per_window if total is None else total + per_window
    # [E3b] Solver gốc: metric = softmax(-series_loss - prior_loss), tức KL càng nhỏ
    # thì càng bất thường. Bỏ softmax (xem trên) nhưng giữ dấu âm để thứ hạng khớp bản gốc.
    return -total / max(1, len(series))

def main():
    parser = parse_common("DCdetector official-source adapter")
    parser.add_argument("--n_heads", type=int, default=1)
    parser.add_argument("--patch_sizes", type=int, nargs="+", default=None)
    parser.set_defaults(epochs=None, batch_size=None)
    args = parser.parse_args()
    # [E3b] Theo scripts/<dataset>.sh gốc (DAMO-DI-ML/KDD2023-DCdetector@9d107ca); các tham số
    # khác (lr 1e-4, d_model 256, e_layers 3, n_heads 1) là mặc định main.py gốc.
    PRESET = {"PSM": dict(epochs=3, batch_size=256),
              "MSL": dict(epochs=3, batch_size=64),
              "SMD": dict(epochs=2, batch_size=256)}
    for _k, _v in PRESET[args.dataset].items():
        if getattr(args, _k) is None:
            setattr(args, _k, _v)
    print(f"[CONFIG] " + " ".join(f"{_k}={getattr(args, _k)}" for _k in PRESET[args.dataset]), flush=True)
    # Original scripts use PSM [1,3,5], MSL [3,5], SMD [5,7].
    # DAMR fixes window=60; [5,7] is incompatible with 60, so SMD uses [5].
    patch_map = {"PSM": [1,3,5], "MSL": [3,5], "SMD": [5]}
    patches = args.patch_sizes or patch_map[args.dataset]
    if any(60 % p != 0 for p in patches):
        raise ValueError(f"Patch sizes {patches} must divide DAMR win_size=60")
    from baselines.DCdetector._original_source.model.DCdetector import DCdetector
    device, split, train_loader, val_loader, test_loader, run_dir, csv_path = setup(args, MODEL_NAME)
    model = DCdetector(
        win_size=60, enc_in=split.n_sensor, c_out=split.n_sensor,
        n_heads=args.n_heads, d_model=args.d_model, e_layers=args.e_layers,
        patch_size=patches, channel=split.n_sensor, d_ff=512,
        dropout=0.0, activation="gelu", output_attention=True
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, _ in train_loader:
            x = to_tc(x, device)
            optimizer.zero_grad(set_to_none=True)
            series, prior = model(x)
            sl, pl = objective(series, prior)
            loss = pl - sl
            if not torch.isfinite(loss):
                raise RuntimeError("DCdetector loss is NaN/Inf")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        # [E3b] Gốc: adjust_learning_rate(opt, epoch0 + 1, lr) -> lr * 0.5**epoch0 sau mỗi
        # epoch (epoch0 đếm từ 0), nên 3 epoch chạy ở lr, lr, lr/2. epoch ở đây đếm từ 1.
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (0.5 ** (epoch - 1))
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
