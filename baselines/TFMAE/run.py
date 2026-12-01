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
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--exp", default="E3b")
    p.add_argument("--variant", default="official_source_adapted")
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--e_layers", type=int, default=None)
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
    csv_path = ROOT / "results" / f"{args.exp}_{model_name}.csv"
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


MODEL_NAME = "TFMAE"

def kl_sum(p, q):
    # Exact KL primitive in the original TFMAE solver.
    return torch.sum(p * (torch.log(p + 1e-4) - torch.log(q + 1e-4)), dim=-1)

def norm_freq(a):
    return a / (a.sum(dim=-1, keepdim=True) + 1e-12)

def tf_objective(tematt, freatt):
    adv = torch.zeros((), device=tematt[0].device)
    con = torch.zeros((), device=tematt[0].device)
    for t, f in zip(tematt, freatt):
        fn = norm_freq(f)
        adv = adv + kl_sum(t, fn.detach()).mean() + kl_sum(fn.detach(), t).mean()
        con = con + kl_sum(fn, t.detach()).mean() + kl_sum(t.detach(), fn).mean()
    n = max(1, len(freatt))
    return adv / n, con / n

def score_fn(model, x):
    tematt, freatt = model(x)
    # One unnormalized symmetric-KL score per input window.
    total = None
    for t, f in zip(tematt, freatt):
        fn = norm_freq(f)
        symmetric_kl = kl_sum(t, fn) + kl_sum(fn, t)
        per_window = symmetric_kl.reshape(symmetric_kl.shape[0], -1).mean(dim=1)
        total = per_window if total is None else total + per_window
    return total / max(1, len(tematt))

def main():
    parser = parse_common("TFMAE official-source adapter")

    parser.add_argument("--seq_size", type=int, default=None)
    parser.add_argument("--fr", type=float, default=None)
    parser.add_argument("--tr", type=float, default=None)

    args = parser.parse_args()

    # Dataset-specific settings based on original TFMAE configs.
    presets = {
        "PSM": {
            "epochs": 1,
            "batch_size": 64,
            "lr": 1e-4,
            "d_model": 128,
            "e_layers": 3,
            "seq_size": 10,
            "fr": 0.1,
            "tr": 0.65,
        },
        "MSL": {
            "epochs": 1,
            "batch_size": 64,
            "lr": 1e-4,
            "d_model": 128,
            "e_layers": 3,
            "seq_size": 10,
            "fr": 0.4,
            "tr": 0.55,
        },
        "SMD": {
            "epochs": 1,
            "batch_size": 64,
            "lr": 1e-4,
            "d_model": 128,
            "e_layers": 3,
            "seq_size": 10,
            "fr": 0.2,
            "tr": 0.05,
        },
    }

    preset = presets[args.dataset]

    # Apply preset values only when no CLI override is provided.
    for key, value in preset.items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    print(
        f"[CONFIG] dataset={args.dataset}, "
        f"epochs={args.epochs}, "
        f"batch_size={args.batch_size}, "
        f"lr={args.lr}, "
        f"d_model={args.d_model}, "
        f"e_layers={args.e_layers}, "
        f"seq_size={args.seq_size}, "
        f"fr={args.fr}, "
        f"tr={args.tr}",
        flush=True,
    )
    from baselines.TFMAE._original_source.model.MTFAE import MTFA
    device, split, train_loader, val_loader, test_loader, run_dir, csv_path = setup(args, MODEL_NAME)
    # The original implementation uses module-global `device` in TemEnc.forward.
    model = MTFA(win_size=60, seq_size=args.seq_size, c_in=split.n_sensor,
                 c_out=split.n_sensor, d_model=args.d_model, e_layers=args.e_layers,
                 fr=args.fr, tr=args.tr, dev=device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, _ in train_loader:
            x = to_tc(x, device)
            optimizer.zero_grad(set_to_none=True)
            tematt, freatt = model(x)
            adv, con = tf_objective(tematt, freatt)
            loss = con - adv
            if not torch.isfinite(loss):
                raise RuntimeError("TFMAE loss is NaN/Inf")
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
