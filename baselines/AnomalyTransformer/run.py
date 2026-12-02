"""Run Anomaly Transformer using the CS313 shared data/metrics pipeline.

Run from repository root:
python baselines/AnomalyTransformer/run.py --dataset PSM --data_path DAMR/data/psm --seed 16 --device cpu --epochs 1

The original method's reconstruction error and association discrepancy are retained.
Scores are aggregated to one scalar per 60-point window because the group protocol
evaluates window-level labels (no point adjustment).
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baselines.AnomalyTransformer.model import AnomalyTransformer
from common.data import load_split
from common.results import record_epoch

MODEL_NAME = "AnomalyTransformer"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def my_kl_loss(p, q):
    """Official Anomaly Transformer KL term; output shape (batch, time)."""
    res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def normalized_prior(prior):
    return prior / (torch.sum(prior, dim=-1, keepdim=True) + 1e-12)


def association_losses(series_list, prior_list):
    """Return the two stop-gradient terms used by the minimax training strategy."""
    series_loss = 0.0
    prior_loss = 0.0
    n_layers = len(prior_list)

    for series, prior in zip(series_list, prior_list):
        prior_norm = normalized_prior(prior)

        series_loss = series_loss + (
            torch.mean(my_kl_loss(series, prior_norm.detach()))
            + torch.mean(my_kl_loss(prior_norm.detach(), series))
        )
        prior_loss = prior_loss + (
            torch.mean(my_kl_loss(prior_norm, series.detach()))
            + torch.mean(my_kl_loss(series.detach(), prior_norm))
        )

    return series_loss / n_layers, prior_loss / n_layers


def make_loader(dataset, batch_size, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def to_time_channel(x, device):
    # common.data returns (B, sensor, time); official model expects (B, time, sensor).
    return x.to(device=device, dtype=torch.float32).transpose(1, 2).contiguous()


def anomaly_scores(model, dataset, args, device):
    """One score per window; high score means more anomalous."""
    loader = make_loader(dataset, args.batch_size, shuffle=False)
    all_scores = []
    model.eval()

    with torch.no_grad():
        for x, _ in loader:
            x = to_time_channel(x, device)
            output, series_list, prior_list, _ = model(x)

            rec_error = torch.mean((output - x) ** 2, dim=-1)  # (B, L)
            series_discrepancy = torch.zeros_like(rec_error)
            prior_discrepancy = torch.zeros_like(rec_error)

            for series, prior in zip(series_list, prior_list):
                prior_norm = normalized_prior(prior)
                series_discrepancy += args.temperature * my_kl_loss(
                    series, prior_norm.detach()
                )
                prior_discrepancy += args.temperature * my_kl_loss(
                    prior_norm, series.detach()
                )

            # Original Anomaly Transformer energy at each time point.
            time_energy = torch.softmax(
                -(series_discrepancy + prior_discrepancy), dim=-1
            ) * rec_error

            # Group evaluation is window-level: reduce 60 timestep energies to 1.
            window_energy = time_energy.mean(dim=1)
            all_scores.append(window_energy.cpu().numpy())

    if not all_scores:
        raise RuntimeError("Không tạo được anomaly score: dataset rỗng.")
    return np.concatenate(all_scores).astype(np.float64)


def train_one_epoch(model, loader, optimizer, device, k):
    model.train()
    total_loss1 = 0.0
    total_loss2 = 0.0
    n_batches = 0

    for x, _ in loader:
        x = to_time_channel(x, device)
        optimizer.zero_grad(set_to_none=True)

        output, series_list, prior_list, _ = model(x)
        rec_loss = F.mse_loss(output, x)
        series_loss, prior_loss = association_losses(series_list, prior_list)

        # Minimax strategy from the official implementation.
        loss1 = rec_loss - k * series_loss
        loss2 = rec_loss + k * prior_loss

        loss1.backward(retain_graph=True)
        loss2.backward()
        optimizer.step()

        total_loss1 += float(loss1.detach().cpu())
        total_loss2 += float(loss2.detach().cpu())
        n_batches += 1

    if n_batches == 0:
        raise RuntimeError("Train loader rỗng; kiểm tra số cửa sổ và batch_size.")
    return total_loss1 / n_batches, total_loss2 / n_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["PSM", "MSL", "SMD"])
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    # Original PSM script uses 3 epochs, batch size 256, k=3 and lr=1e-4.
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--k", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=50.0)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=3)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--exp", default="E3b")
    args = parser.parse_args()

    # Dataset-specific training presets from original scripts.
    presets = {
        "PSM": {"epochs": 3, "batch_size": 256},
        "MSL": {"epochs": 3, "batch_size": 256},
        "SMD": {"epochs": 10, "batch_size": 256},
    }

    preset = presets[args.dataset]

    # Preserve explicit command-line overrides for smoke tests.
    if args.epochs is None:
        args.epochs = preset["epochs"]

    if args.batch_size is None:
        args.batch_size = preset["batch_size"]

    print(
        f"[CONFIG] dataset={args.dataset}, "
        f"epochs={args.epochs}, "
        f"batch_size={args.batch_size}",
        flush=True
    )

    set_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA không khả dụng; tự chuyển sang CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"[INFO] Model={MODEL_NAME} dataset={args.dataset} seed={args.seed}")
    print(f"[INFO] Data path: {args.data_path}")
    print(f"[INFO] Device: {device}")

    split = load_split(args.dataset, args.data_path, seed=args.seed)
    print(
        f"[DATA] sensors={split.n_sensor} | "
        f"train_windows={len(split.train)} | val_windows={len(split.val)} | "
        f"test_windows={len(split.test)}"
    )
    if split.n_sensor <= 0:
        raise RuntimeError("n_sensor không hợp lệ.")

    train_loader = make_loader(split.train, args.batch_size, shuffle=True)
    model = AnomalyTransformer(
        win_size=60,
        enc_in=split.n_sensor,
        c_out=split.n_sensor,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        activation="gelu",
        output_attention=True,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_dir = os.path.join(
        ROOT, "checkpoints", args.exp, MODEL_NAME,
        f"{args.dataset}_seed_{args.seed}"
    )
    csv_path = os.path.join(ROOT, "results", f"{args.exp}_{MODEL_NAME}.csv")
    os.makedirs(run_dir, exist_ok=True)

    # Avoid silently appending duplicate epoch rows if the same run is repeated.
    if os.path.exists(csv_path):
        import csv
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        exists = any(
            row.get("model") == MODEL_NAME
            and row.get("dataset") == args.dataset
            and row.get("seed") == str(args.seed)
            for row in rows
        )
        if exists:
            raise RuntimeError(
                f"Đã có kết quả {MODEL_NAME}/{args.dataset}/seed {args.seed} trong {csv_path}. "
                "Hãy sao lưu rồi xóa các dòng run cũ trước khi chạy lại để tránh trùng epoch."
            )

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        loss1, loss2 = train_one_epoch(
            model, train_loader, optimizer, device, args.k
        )

        # Validation contains only normal training windows; test is never used
        # for early stopping, threshold selection or hyperparameter tuning.
        val_scores = anomaly_scores(model, split.val, args, device)
        test_scores = anomaly_scores(model, split.test, args, device)

        metrics = record_epoch(
            run_dir,
            csv_path,
            model=MODEL_NAME,
            variant=args.variant,
            dataset=args.dataset,
            seed=args.seed,
            epoch=epoch,
            test_scores=test_scores,
            test_labels=split.test_labels,
            val_scores=val_scores,
            runtime_s=time.time() - start,
        )

        print(
            f"[EPOCH {epoch:02d}/{args.epochs}] "
            f"loss1={loss1:.6f} loss2={loss2:.6f} | "
            f"AUROC={metrics['auroc']:.4f} "
            f"AUPRC={metrics['auprc']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"flagged_rate={metrics['flagged_rate']:.4f}",
            flush=True,
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "args": vars(args),
                "n_sensor": split.n_sensor,
                "seed": args.seed,
                "dataset": args.dataset,
            },
            os.path.join(run_dir, "model_last.pt"),
        )
         # Match the original Anomaly Transformer LR decay:
         # Halve the learning rate after every epoch.
        for param_group in optimizer.param_groups:
            param_group["lr"] = args.lr * (0.5 ** (epoch - 1))

    print("[DONE] Hoàn thành Anomaly Transformer.")
    print(f"[CSV] {csv_path}")
    print(f"[CHECKPOINT] {os.path.join(run_dir, 'model_last.pt')}")


if __name__ == "__main__":
    main()
