#!/usr/bin/env python3
"""E6 Module 1: MSL t-SNE comparison for E2 full vs E4 wo_temp_multihead."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from e6_common import (
    CHECKPOINT_TAGS,
    DEFAULT_CHECKPOINT_FILE,
    DEFAULT_OUTPUT_DIR,
    build_test_loader,
    checkpoint_tag,
    configure_logger,
    extract_heads,
    make_stratified_indices,
    portable_path,
    resolve_checkpoint,
    seed_everything,
)
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

CLASS_STYLES = [
    (0, "Normal", "#1f77b4", 2),
    (1, "Anomaly", "#d62728", 3),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument(
        "--e2-root",
        type=Path,
        required=True,
        help="Thư mục chứa checkpoints/E2/... hoặc trực tiếp thư mục E2",
    )
    parser.add_argument(
        "--e4-root",
        type=Path,
        required=True,
        help="Thư mục chứa checkpoints/E4/... hoặc trực tiếp thư mục E4",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[16, 17, 18])
    parser.add_argument(
        "--checkpoint-file",
        default=DEFAULT_CHECKPOINT_FILE,
        choices=list(CHECKPOINT_TAGS),
        help="model_last.pt (epoch cuối) cho kết quả chính; model.pt (chọn theo test) cho bảng phụ",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--max-points",
        type=int,
        default=3000,
        help="Số cửa sổ tối đa đưa vào t-SNE; 0 nghĩa là dùng toàn bộ",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Seed cố định để lấy cùng test windows cho mọi seed/model",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Kết quả ghi vào <output-dir>/<last|best_test>/ theo --checkpoint-file",
    )
    return parser.parse_args()


def safe_silhouette(features: np.ndarray, labels: np.ndarray, metric: str) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(labels) <= len(unique_labels):
        return float("nan")
    try:
        return float(silhouette_score(features, labels, metric=metric))
    except Exception:
        return float("nan")


def _scatter_panel(ax, xy, labels, title):
    for label, label_name, color, zorder in CLASS_STYLES:
        mask = labels == label
        if mask.any():
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=9 if label == 1 else 7,
                alpha=0.72 if label == 1 else 0.50,
                color=color,
                label=f"{label_name} (n={int(mask.sum())})",
                zorder=zorder,
                rasterized=True,
            )
    ax.set_title(title)
    ax.set_xlabel("t-SNE component 1")
    ax.set_ylabel("t-SNE component 2")
    ax.legend(markerscale=1.5, frameon=True)


def plot_comparison(full_xy, ablation_xy, labels, seed, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    panels = [
        (axes[0], full_xy, "DAMR full (E2, 3 projection heads)"),
        (axes[1], ablation_xy, "DAMR w/o temperature & multi-head (E4, 1 head)"),
    ]
    for ax, xy, title in panels:
        _scatter_panel(ax, xy, labels, title)
    fig.suptitle(f"MSL test-window embeddings | seed={seed}", fontsize=13)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all_seeds(
    coords_by_seed: dict[int, dict[str, np.ndarray]], labels: np.ndarray, out_path: Path
):
    seeds = list(coords_by_seed.keys())
    n_rows = len(seeds)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(14, 5 * n_rows), squeeze=False, constrained_layout=True
    )
    for row_idx, seed in enumerate(seeds):
        pair = coords_by_seed[seed]
        _scatter_panel(
            axes[row_idx, 0],
            pair["DAMR_full_E2"],
            labels,
            f"Seed {seed} — DAMR full (E2, 3 heads)",
        )
        _scatter_panel(
            axes[row_idx, 1],
            pair["DAMR_wo_temp_multihead_E4"],
            labels,
            f"Seed {seed} — DAMR w/o temp & multi-head (E4, 1 head)",
        )
    fig.suptitle("MSL test-window t-SNE comparison across seeds", fontsize=14)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device(
        args.device
        if args.device.startswith("cpu") or torch.cuda.is_available()
        else "cpu"
    )
    out_root = args.output_dir / checkpoint_tag(args.checkpoint_file)
    output_dir = out_root / "tsne_msl"
    log_dir = out_root / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(log_dir / "E6_module1_tsne_MSL.log", "e6_tsne_msl")
    logger.info(
        "Starting E6 Module 1 | device=%s | seeds=%s | checkpoint=%s",
        device,
        args.seeds,
        args.checkpoint_file,
    )
    logger.info(
        "No training/fine-tuning will be performed; checkpoints are inference-only."
    )

    # The MSL test loader is identical across checkpoints because it is built from the
    # same data_loader.py and checkpoint window/step metadata. A single deterministic
    # sampled index array is reused for every seed and both variants.
    shared_indices = None
    reference_labels = None
    manifest = []
    summary_rows = []
    coords_by_seed = {}

    for seed in args.seeds:
        seed_everything(seed)
        e2_ckpt = resolve_checkpoint(
            args.e2_root,
            "E2",
            "MSL",
            seed,
            variant="full",
            filename=args.checkpoint_file,
        )
        e4_ckpt = resolve_checkpoint(
            args.e4_root,
            "E4",
            "MSL",
            seed,
            variant="wo_temp_multihead",
            filename=args.checkpoint_file,
        )
        logger.info("Seed %s | E2 checkpoint: %s", seed, e2_ckpt)
        logger.info("Seed %s | E4 checkpoint: %s", seed, e4_ckpt)

        full_model, full_A, full_loader, full_info = build_test_loader(
            e2_ckpt,
            "MSL",
            args.data_path,
            args.batch_size,
            device,
            expected_variant="full",
            expected_seed=seed,
        )
        ab_model, ab_A, ab_loader, ab_info = build_test_loader(
            e4_ckpt,
            "MSL",
            args.data_path,
            args.batch_size,
            device,
            expected_variant="wo_temp_multihead",
            expected_seed=seed,
        )
        if (full_info["win_size"], full_info["step"]) != (
            ab_info["win_size"],
            ab_info["step"],
        ):
            raise RuntimeError(f"Seed {seed}: E2/E4 khác win_size hoặc step.")
        if full_info["num_heads"] != 3:
            raise ValueError(
                f"Seed {seed}: E2 DAMR full phải có 3 head, nhận {full_info['num_heads']}."
            )
        if ab_info["num_heads"] != 1:
            raise ValueError(
                f"Seed {seed}: E4 wo_temp_multihead phải có 1 head, nhận {ab_info['num_heads']}."
            )

        full_heads, full_labels = extract_heads(full_model, full_A, full_loader, device)
        ab_heads, ab_labels = extract_heads(ab_model, ab_A, ab_loader, device)
        if not np.array_equal(full_labels, ab_labels):
            raise RuntimeError(
                f"Seed {seed}: nhãn/cửa sổ test giữa E2 và E4 không khớp."
            )
        if reference_labels is None:
            reference_labels = full_labels.copy()
            shared_indices = make_stratified_indices(
                reference_labels, args.max_points, args.sample_seed
            )
        elif not np.array_equal(reference_labels, full_labels):
            raise RuntimeError(
                "Các seed tạo ra labels khác nhau; kiểm tra dữ liệu và preprocessing."
            )

        # Same representation as DAMR's get_features(): mean over projection heads.
        full_embedding = full_heads.mean(axis=1)
        # E4 wo_temp_multihead has one head, so mean(axis=1) is that head itself.
        ab_embedding = ab_heads.mean(axis=1)
        labels_sampled = full_labels[shared_indices]
        n_points = len(shared_indices)
        if n_points < 4:
            raise ValueError("Cần ít nhất 4 test windows để chạy t-SNE.")
        perplexity = min(30.0, max(2.0, float((n_points - 1) / 3.0)))

        # Separate t-SNE fits are intentional: checkpoint latent spaces are not aligned.
        # Interpret each panel's class separation, not coordinate-to-coordinate distances.
        seed_out = output_dir / f"seed_{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)
        plot_path = seed_out / f"E6_MSL_tsne_comparison_seed_{seed}.png"
        model_specs = [
            ("DAMR_full_E2", full_embedding, e2_ckpt, full_info),
            ("DAMR_wo_temp_multihead_E4", ab_embedding, e4_ckpt, ab_info),
        ]
        coordinates = {}
        for model_name, features, ckpt_path, info in model_specs:
            sampled_features = features[shared_indices]
            reducer = TSNE(
                n_components=2,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                random_state=args.sample_seed,
            )
            xy = reducer.fit_transform(sampled_features)
            coordinates[model_name] = xy
            pd.DataFrame(
                {
                    "window_index": shared_indices,
                    "label": labels_sampled,
                    "tsne_1": xy[:, 0],
                    "tsne_2": xy[:, 1],
                }
            ).to_csv(seed_out / f"{model_name}_coordinates.csv", index=False)

            sil_emb = safe_silhouette(sampled_features, labels_sampled, metric="cosine")
            sil_tsne = safe_silhouette(xy, labels_sampled, metric="euclidean")
            summary_rows.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "checkpoint_file": args.checkpoint_file,
                    "checkpoint": portable_path(ckpt_path),
                    "checkpoint_epoch": info["epoch"],
                    "test_auroc_at_save": info["test_auroc_at_save"],
                    "n_test_windows": int(len(full_labels)),
                    "n_tsne_points": int(n_points),
                    "normal_points": int((labels_sampled == 0).sum()),
                    "anomaly_points": int((labels_sampled == 1).sum()),
                    "perplexity": perplexity,
                    "silhouette_embedding": sil_emb,
                    "silhouette_tsne": sil_tsne,
                    "plot": portable_path(plot_path, output_dir),
                }
            )

        plot_comparison(
            coordinates["DAMR_full_E2"],
            coordinates["DAMR_wo_temp_multihead_E4"],
            labels_sampled,
            seed,
            plot_path,
        )
        coords_by_seed[seed] = coordinates

        record = {
            "seed": seed,
            "checkpoint_file": args.checkpoint_file,
            "e2_checkpoint": portable_path(e2_ckpt),
            "e4_checkpoint": portable_path(e4_ckpt),
            "e2_checkpoint_epoch": full_info["epoch"],
            "e4_checkpoint_epoch": ab_info["epoch"],
            "n_test_windows": int(len(full_labels)),
            "n_tsne_points": int(n_points),
            "normal_points": int((labels_sampled == 0).sum()),
            "anomaly_points": int((labels_sampled == 1).sum()),
            "perplexity": perplexity,
            "plot": portable_path(plot_path, output_dir),
            "interpretation": "Hai panel fit t-SNE độc lập; không so sánh trực tiếp tọa độ/khoảng cách giữa hai panel.",
        }
        manifest.append(record)
        logger.info(
            "Seed %s completed | windows=%d | sampled=%d | plot=%s",
            seed,
            len(full_labels),
            n_points,
            plot_path,
        )
        del full_model, ab_model, full_heads, ab_heads, full_embedding, ab_embedding
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_seeds_plot = output_dir / "E6_MSL_tsne_all_seeds.png"
    plot_all_seeds(coords_by_seed, reference_labels[shared_indices], all_seeds_plot)
    logger.info("Saved combined all-seeds plot: %s", all_seeds_plot)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "tsne_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    logger.info(
        "t-SNE quantitative summary:\n%s",
        summary_df[
            [
                "seed",
                "model",
                "n_tsne_points",
                "silhouette_embedding",
                "silhouette_tsne",
            ]
        ].to_string(index=False),
    )

    manifest_path = output_dir / "tsne_run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Module 1 completed. Summary CSV: %s | Manifest: %s", summary_csv, manifest_path
    )


if __name__ == "__main__":
    main()
