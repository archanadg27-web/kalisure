"""Small shared helpers: config loading, seeding, severity classes, results folder safety."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Four severity classes with NO gaps (boundaries chosen so every value lands in exactly one class):
#   0: K < 3.5   1: 3.5 <= K <= 5.0   2: 5.0 < K < 6.0   3: K >= 6.0
SEVERITY_LABELS = [
    "Low (<3.5)",
    "Reference (3.5-5.0)",
    "Raised (>5.0 to <6.0)",
    "Severe (>=6.0)",
]


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml (default: project root) into a plain dict."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    """Relative paths in the config are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    """Seed every random number generator we use, for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is only needed from Stage 5, so import lazily
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def severity_class(k, edges=(3.5, 5.0, 6.0)) -> np.ndarray:
    """Map potassium (mEq/L) to severity class 0-3 (see SEVERITY_LABELS). Works on arrays."""
    k = np.asarray(k, dtype=float)
    lo, mid, hi = edges
    return np.select(
        [k < lo, k <= mid, k < hi],  # <3.5 | 3.5..5.0 inclusive | >5.0..<6.0
        [0, 1, 2],
        default=3,  # >= 6.0
    )


def results_dir(cfg: dict, dataset) -> Path:
    """Where this run's tables/figures go. Synthetic labels can never land in the 'real' folder."""
    sub = "SYNTHETIC" if dataset.is_synthetic_labels else "real"
    out = resolve_path(cfg["results"]["dir"]) / sub
    out.mkdir(parents=True, exist_ok=True)
    return out


def assert_demo_safe(dataset) -> None:
    """Stage 9 guard: the public demo must never load a dataset holding real patient data."""
    if dataset.contains_real_patient_data:
        raise RuntimeError(
            f"Dataset '{dataset.name}' contains real patient data. "
            "The public demo may only use PTB-XL samples or synthetic ECGs."
        )
