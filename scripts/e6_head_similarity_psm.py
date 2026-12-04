#!/usr/bin/env python3
"""E6 Module 2: pairwise cosine similarity of DAMR's three heads on PSM."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from e6_common import (
    CHECKPOINT_TAGS,
    DEFAULT_CHECKPOINT_FILE,
    DEFAULT_OUTPUT_DIR,
    build_test_loader,
    checkpoint_tag,
    configure_logger,
    extract_heads,
    portable_path,
    resolve_checkpoint,
    seed_everything,
)

EXPECTED_PAIRS = ["Head_1-Head_2", "Head_1-Head_3", "Head_2-Head_3"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        required=True,
        help="Thư mục chứa checkpoints/E2/PSM_seed_... hoặc trực tiếp thư mục E2",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(16, 26)))
    parser.add_argument(
        "--checkpoint-file",
        default=DEFAULT_CHECKPOINT_FILE,
        choices=list(CHECKPOINT_TAGS),
        help="model_last.pt (epoch cuối) cho kết quả chính; model.pt (chọn theo test) cho bảng phụ",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Kết quả ghi vào <output-dir>/<last|best_test>/ theo --checkpoint-file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục từ result_head_ablation.csv hiện có và bỏ qua các seed đã đủ 3 cặp head",
    )
    return parser.parse_args()


def _format_mean_std(values: np.ndarray) -> tuple[float, float, str]:
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return float("nan"), float("nan"), "nan ± nan"
    mean = float(valid.mean())
    std = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    return mean, std, f"{mean:.4f} ± {std:.4f}"


def result(
    seed: int,
    head_embeddings: np.ndarray,
    labels: np.ndarray,
    checkpoint: Path,
    checkpoint_file: str,
    info: dict,
) -> list[dict]:
    """Compute per-window pairwise cosine similarity for the 3 heads within one seed."""
    n_heads = head_embeddings.shape[1]
    if n_heads != 3:
        raise ValueError(
            f"E6 yêu cầu đúng 3 head từ DAMR full, nhưng checkpoint có {n_heads}."
        )
    normalized = F.normalize(torch.from_numpy(head_embeddings).float(), p=2, dim=-1)
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    rows = []
    for i, j in combinations(range(n_heads), 2):
        per_window = F.cosine_similarity(
            normalized[:, i, :], normalized[:, j, :], dim=-1
        )
        values = per_window.cpu().numpy()
        mean_cos_normal = (
            float(values[normal_mask].mean()) if normal_mask.any() else float("nan")
        )
        mean_cos_anomaly = (
            float(values[anomaly_mask].mean()) if anomaly_mask.any() else float("nan")
        )
        rows.append(
            {
                "seed": int(seed),
                "dataset": "PSM",
                "head_pair": f"Head_{i + 1}-Head_{j + 1}",
                "n_windows": int(values.size),
                "mean_cosine_similarity": float(values.mean()),
                "std_within_seed_windows": float(values.std(ddof=1))
                if values.size > 1
                else 0.0,
                "mean_cos_normal": mean_cos_normal,
                "mean_cos_anomaly": mean_cos_anomaly,
                "checkpoint_file": checkpoint_file,
                "checkpoint": portable_path(checkpoint),
                "checkpoint_epoch": info["epoch"],
                "test_auroc_at_save": info["test_auroc_at_save"],
            }
        )
    return rows


def save_result(rows: list[dict], result_csv: Path) -> pd.DataFrame:
    """Persist per-seed head similarity rows to result_head_ablation.csv."""
    result_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(result_csv, index=False, encoding="utf-8")
    return df


def final_result(
    result_csv: Path,
    final_csv: Path,
    logger,
    seeds: list[int],
    checkpoint_file: str,
) -> pd.DataFrame:
    """Aggregate mean ± std across seeds for each head pair -> final_head_ablation.csv.

    Chỉ lấy các seed trong `seeds` và đúng `checkpoint_file`, để không trộn kết quả cũ.
    """
    expected_n_seeds = len(seeds)
    df = pd.read_csv(result_csv)
    df = df[df["seed"].isin(seeds) & (df["checkpoint_file"] == checkpoint_file)]
    rows = []
    for pair in EXPECTED_PAIRS:
        pair_df = df.loc[df["head_pair"] == pair]
        values = pair_df["mean_cosine_similarity"].dropna().to_numpy(dtype=float)
        if len(values) == 0:
            raise RuntimeError(f"Không có kết quả cho {pair} trong {result_csv}")
        if len(values) != expected_n_seeds:
            logger.warning(
                "Pair %s có %d seed trong %s, khác số seed yêu cầu (%d).",
                pair,
                len(values),
                result_csv,
                expected_n_seeds,
            )
        mean, std, mean_std_str = _format_mean_std(values)
        norm_vals = (
            pair_df["mean_cos_normal"].to_numpy(dtype=float)
            if "mean_cos_normal" in pair_df
            else np.array([])
        )
        anom_vals = (
            pair_df["mean_cos_anomaly"].to_numpy(dtype=float)
            if "mean_cos_anomaly" in pair_df
            else np.array([])
        )
        norm_mean, norm_std, norm_str = _format_mean_std(norm_vals)
        anom_mean, anom_std, anom_str = _format_mean_std(anom_vals)
        rows.append(
            {
                "head_pair": pair,
                "checkpoint_file": checkpoint_file,
                "seeds": " ".join(str(s) for s in sorted(pair_df["seed"].unique())),
                "n_seeds": int(len(values)),
                "mean_cosine_similarity": mean,
                "std_across_seeds": std,
                "mean_plus_minus_std": mean_std_str,
                "mean_cos_normal": norm_mean,
                "std_cos_normal": norm_std,
                "normal_mean_plus_minus_std": norm_str,
                "mean_cos_anomaly": anom_mean,
                "std_cos_anomaly": anom_std,
                "anomaly_mean_plus_minus_std": anom_str,
            }
        )
    final = pd.DataFrame(rows)
    final.to_csv(final_csv, index=False, encoding="utf-8")
    logger.info(
        "Final mean ± std across seeds:\n%s",
        final[
            [
                "head_pair",
                "n_seeds",
                "mean_plus_minus_std",
                "normal_mean_plus_minus_std",
                "anomaly_mean_plus_minus_std",
            ]
        ].to_string(index=False),
    )
    return final


def main():
    args = parse_args()
    device = torch.device(
        args.device
        if args.device.startswith("cpu") or torch.cuda.is_available()
        else "cpu"
    )
    out_root = args.output_dir / checkpoint_tag(args.checkpoint_file)
    result_dir = out_root / "head_similarity_psm"
    log_dir = out_root / "logs"
    result_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(
        log_dir / "E6_module2_head_similarity_PSM.log", "e6_head_similarity_psm"
    )
    result_csv = result_dir / "result_head_ablation.csv"
    final_csv = result_dir / "final_head_ablation.csv"
    logger.info(
        "Starting E6 Module 2 | device=%s | seeds=%s | checkpoint=%s | resume=%s",
        device,
        args.seeds,
        args.checkpoint_file,
        args.resume,
    )
    logger.info("Only E2 DAMR full checkpoints are accepted; no training/fine-tuning.")

    rows: list[dict] = []
    completed_seeds: set[int] = set()
    if args.resume and result_csv.is_file():
        existing_df = pd.read_csv(result_csv)
        if not existing_df.empty and {"seed", "head_pair", "checkpoint_file"}.issubset(
            existing_df.columns
        ):
            # Chỉ giữ dòng thuộc --seeds và cùng --checkpoint-file; dòng khác bị bỏ.
            dropped = len(existing_df)
            existing_df = existing_df[
                existing_df["seed"].isin(args.seeds)
                & (existing_df["checkpoint_file"] == args.checkpoint_file)
            ]
            dropped -= len(existing_df)
            if dropped:
                logger.warning(
                    "Resume: bỏ %d dòng cũ không thuộc --seeds hoặc khác checkpoint.",
                    dropped,
                )
            for seed_val, grp in existing_df.groupby("seed"):
                if set(grp["head_pair"].tolist()) >= set(EXPECTED_PAIRS):
                    completed_seeds.add(int(seed_val))
            # Keep only rows from fully completed seeds to avoid partial duplicates.
            existing_clean = existing_df[existing_df["seed"].isin(completed_seeds)]
            rows = existing_clean.to_dict(orient="records")
            logger.info(
                "Resuming from %s | completed seeds skipped: %s",
                result_csv,
                sorted(completed_seeds),
            )
        elif not existing_df.empty:
            raise ValueError(
                f"{result_csv} thiếu cột seed/head_pair/checkpoint_file (bản cũ?). "
                "Xóa file hoặc chạy không có --resume."
            )

    for seed in args.seeds:
        if seed in completed_seeds:
            logger.info("Seed %s already complete in %s; skipping.", seed, result_csv)
            continue
        seed_everything(seed)
        checkpoint = resolve_checkpoint(
            args.checkpoint_root,
            "E2",
            "PSM",
            seed,
            variant="full",
            filename=args.checkpoint_file,
        )
        logger.info("Seed %s | checkpoint: %s", seed, checkpoint)
        model, adjacency, test_loader, info = build_test_loader(
            checkpoint,
            "PSM",
            args.data_path,
            args.batch_size,
            device,
            expected_variant="full",
            expected_seed=seed,
        )
        if info["num_heads"] != 3:
            raise ValueError(
                f"Seed {seed}: expected 3 heads in E2 full, got {info['num_heads']}."
            )
        heads, labels = extract_heads(model, adjacency, test_loader, device)
        if heads.shape[1] != 3:
            raise ValueError(
                f"Seed {seed}: model emitted {heads.shape[1]} projection heads."
            )
        pair_rows = result(seed, heads, labels, checkpoint, args.checkpoint_file, info)
        rows.extend(pair_rows)
        save_result(rows, result_csv)
        logger.info(
            "Seed %s completed | windows=%d | %s",
            seed,
            len(labels),
            "; ".join(
                f"{r['head_pair']}={r['mean_cosine_similarity']:.6f}" for r in pair_rows
            ),
        )
        del model, heads
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final_result(result_csv, final_csv, logger, args.seeds, args.checkpoint_file)
    logger.info("Saved per-seed result: %s", result_csv)
    logger.info("Saved across-seed summary: %s", final_csv)
    logger.info("Module 2 completed.")


if __name__ == "__main__":
    main()
