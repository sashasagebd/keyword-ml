"""Metrics and loading saved per-clip predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}


def run_dir(cfg, model: str, frac: float, seed: int) -> Path:
    return cfg["paths"]["runs_dir"] / model / f"frac{frac:g}" / f"seed{seed}"


def load_preds(cfg, model: str, frac: float, cond: str) -> np.ndarray | None:
    """(n_seeds, n_test) predictions for one model/size/condition, or None if incomplete."""
    rows = []
    for s in cfg["seeds"]:
        p = run_dir(cfg, model, frac, s) / f"preds_{cond}.npy"
        if not p.exists():
            return None
        rows.append(np.load(p))
    return np.stack(rows)
