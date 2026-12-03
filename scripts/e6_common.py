#!/usr/bin/env python3
"""Shared checkpoint/data utilities for E6. No training is performed here."""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DAMR_DIR = ROOT / "DAMR"
if str(DAMR_DIR) not in sys.path:
    sys.path.insert(0, str(DAMR_DIR))

from DAMR.data_loader import get_loader_segment
from DAMR.model import DAMR


def configure_logger(log_path: Path, name: str) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was added
        return torch.load(path, map_location=device)


def resolve_checkpoint(
    root: Path,
    stage: str,
    dataset: str,
    seed: int,
    variant: str = "full",
    filename: str = "model.pt",
) -> Path:
    """Resolve the canonical E2/E4 checkpoint, allowing an artifact root prefix."""
    run_name = (
        f"{dataset}_seed_{seed}"
        if variant == "full"
        else f"{dataset}_{variant}_seed_{seed}"
    )
    relative = Path("checkpoints") / stage / run_name / "saved_models" / filename
    candidates = [root / relative, root / stage / run_name / "saved_models" / filename]
    # Also accept a directory which is itself the checkpoint run or saved_models folder.
    candidates.extend(
        [
            root / run_name / "saved_models" / filename,
            root / "saved_models" / filename,
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Artifact zips sometimes add one or more wrapper directories.
    matches = list(root.rglob(relative.name)) if root.exists() else []
    matches = [p for p in matches if p.as_posix().endswith(relative.as_posix())]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            f"Có nhiều checkpoint phù hợp {relative} dưới {root}: {matches}"
        )
    raise FileNotFoundError(f"Không tìm thấy checkpoint: {relative} dưới {root}")


def build_test_loader(
    checkpoint_path: Path,
    dataset: str,
    data_path: Path,
    batch_size: int,
    device: torch.device,
    expected_variant: str | None = None,
    expected_seed: int | None = None,
):
    """Rebuild the exact DAMR architecture and test loader from checkpoint metadata."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = safe_torch_load(checkpoint_path, device)
    cfg = checkpoint.get("args")
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Checkpoint {checkpoint_path} không có metadata args. "
            "Cần checkpoint E2/E4 được lưu với --log_extra=True."
        )

    if cfg.get("dataset") is not None and str(cfg["dataset"]) != str(dataset):
        raise ValueError(
            f"Checkpoint {checkpoint_path} có dataset={cfg['dataset']!r}, không khớp yêu cầu {dataset!r}."
        )
    if (
        expected_variant is not None
        and cfg.get("variant") is not None
        and str(cfg["variant"]) != str(expected_variant)
    ):
        raise ValueError(
            f"Checkpoint {checkpoint_path} có variant={cfg['variant']!r}, không khớp yêu cầu {expected_variant!r}."
        )
    if (
        expected_seed is not None
        and cfg.get("seed") is not None
        and int(cfg["seed"]) != int(expected_seed)
    ):
        raise ValueError(
            f"Checkpoint {checkpoint_path} có seed={cfg['seed']!r}, không khớp yêu cầu {expected_seed!r}."
        )

    win_size = int(cfg.get("win_size", 60))
    step = int(cfg.get("step", 10))
    test_loader = get_loader_segment(
        str(data_path),
        batch_size=batch_size,
        win_size=win_size,
        step=step,
        mode="test",
        dataset=dataset,
    )
    n_sensor = int(test_loader.dataset.channels)

    required = [
        "hidden_dim",
        "dropout_rate",
        "depth",
        "out_channels",
        "num_heads",
        "MSASB",
        "adaptive_filter",
        "input_channels",
        "conv_hidden",
    ]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise KeyError(f"Checkpoint thiếu cấu hình model: {missing}")

    model = DAMR(
        win_size,
        int(cfg["hidden_dim"]),
        float(cfg["dropout_rate"]),
        int(cfg["depth"]),
        n_sensor,
        int(cfg["out_channels"]),
        int(cfg["num_heads"]),
        bool(cfg["MSASB"]),
        bool(cfg["adaptive_filter"]),
        int(cfg["input_channels"]),
        int(cfg["conv_hidden"]),
        global_filter=bool(cfg.get("global_filter", True)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    # A is persisted by E2/E4 and is passed to forward for interface compatibility.
    # The current DAMR.forward signature accepts A but does not use it internally.
    if "A" not in checkpoint:
        raise KeyError(f"Checkpoint thiếu ma trận A: {checkpoint_path}")
    adjacency = checkpoint["A"].to(device)

    info = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "test_auroc_at_save": checkpoint.get("test_auroc"),
        "num_heads": int(cfg["num_heads"]),
        "win_size": win_size,
        "step": step,
        "fixed_temp": float(cfg.get("fixed_temp", 0.0)),
        "seed": cfg.get("seed"),
        "variant": cfg.get("variant"),
        "n_sensor": n_sensor,
    }
    return model, adjacency, test_loader, info


@torch.inference_mode()
def extract_heads(model, adjacency, loader, device: torch.device):
    """Return embeddings [n_windows, n_heads, embedding_dim] and window labels."""
    all_embeddings, all_labels = [], []
    for x, labels in loader:
        projections = model(x.to(device), adjacency)
        if not isinstance(projections, (list, tuple)) or not projections:
            raise TypeError("DAMR.forward phải trả về list các projection head.")
        # MultiHeadProjector returns one [batch, embedding_dim] tensor per head.
        if any(z.ndim != 2 for z in projections):
            raise ValueError(
                f"Embedding head phải có shape [B,D], nhận {[tuple(z.shape) for z in projections]}"
            )
        all_embeddings.append(torch.stack(projections, dim=1).float().cpu().numpy())
        all_labels.append(torch.as_tensor(labels).cpu().numpy().reshape(-1))
    if not all_embeddings:
        raise RuntimeError("Test loader không có batch nào.")
    return np.concatenate(all_embeddings, axis=0), np.concatenate(all_labels).astype(
        int
    )


def make_stratified_indices(
    labels: np.ndarray, max_points: int, random_state: int
) -> np.ndarray:
    """One deterministic, class-stratified window sample shared by all model seeds."""
    if max_points <= 0 or len(labels) <= max_points:
        return np.arange(len(labels), dtype=int)
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) == 1:
        return np.sort(rng.choice(len(labels), size=max_points, replace=False))

    # Allocate proportionally, then distribute rounding remainder deterministically.
    quotas = np.floor(counts / counts.sum() * max_points).astype(int)
    quotas = np.maximum(quotas, 1)
    while quotas.sum() > max_points:
        candidates = np.where(quotas > 1)[0]
        quotas[
            candidates[
                np.argmax(
                    quotas[candidates] - counts[candidates] / counts.sum() * max_points
                )
            ]
        ] -= 1
    while quotas.sum() < max_points:
        candidates = np.where(quotas < counts)[0]
        if not len(candidates):
            break
        deficits = counts[candidates] / counts.sum() * max_points - quotas[candidates]
        quotas[candidates[np.argmax(deficits)]] += 1

    selected = []
    for cls, take in zip(classes, quotas):
        class_indices = np.flatnonzero(labels == cls)
        selected.extend(
            rng.choice(class_indices, size=int(take), replace=False).tolist()
        )
    return np.sort(np.asarray(selected, dtype=int))
