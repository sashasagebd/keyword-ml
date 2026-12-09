"""Hierarchical, paired bootstrap over test speakers and training seeds.

Each resample:
  1. draws test *speakers* with replacement (all of a speaker's clips come along, so
     correlated clips from one voice aren't treated as independent evidence), and
  2. draws seeds with replacement (captures training-run / training-subset variability).
The same speaker draw and seed draw are applied to every model, so the CI on a
difference (A - B) is paired. Seed s is paired with seed s because both models were
trained on the same subset for that seed.

Resampling speakers is expressed as per-clip integer weights, so accuracy and macro-F1
for thousands of resamples reduce to a few matrix products.
"""
from __future__ import annotations

import numpy as np


def _weighted_metrics(W: np.ndarray, y: np.ndarray, p: np.ndarray, n_classes: int):
    """W: (B, N) clip weights. Returns accuracy (B,) and macro-F1 (B,).
    Macro-F1 averages over classes present in y_true or y_pred (sklearn's convention)."""
    correct = (y == p).astype(np.float32)
    eye = np.eye(n_classes, dtype=np.float32)
    Y, P = eye[y], eye[p]
    total = W.sum(axis=1)
    acc = (W @ correct) / total
    tp = W @ (Y * correct[:, None])
    denom = W @ Y + W @ P
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denom > 0, 2 * tp / denom, np.nan)
    return acc, np.nanmean(f1, axis=1)


def bootstrap_samples(y: np.ndarray, speakers: np.ndarray, preds: dict[str, np.ndarray],
                      n_boot: int = 10_000, seed: int = 0, n_classes: int | None = None,
                      chunk: int = 250) -> dict[str, dict[str, np.ndarray]]:
    """preds[model] has shape (n_seeds, n_clips). Returns {model: {"acc": (n_boot,), "macro_f1": (n_boot,)}}."""
    y = np.asarray(y)
    n_seeds = {v.shape[0] for v in preds.values()}
    if len(n_seeds) != 1:
        raise ValueError("all models need the same number of seeds for a paired bootstrap")
    S = n_seeds.pop()
    n_classes = n_classes or int(max(y.max(), *(v.max() for v in preds.values()))) + 1
    _, spk = np.unique(np.asarray(speakers), return_inverse=True)
    K = spk.max() + 1
    rng = np.random.default_rng(seed)
    out = {m: {"acc": np.empty(n_boot), "macro_f1": np.empty(n_boot)} for m in preds}
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        counts = rng.multinomial(K, np.full(K, 1.0 / K), size=b)  # (b, K) speaker multiplicities
        W = counts[:, spk].astype(np.float32)                      # (b, N) clip weights
        seed_idx = rng.integers(0, S, size=(b, S))                 # shared across models -> paired
        for m, P in preds.items():
            per_seed = [_weighted_metrics(W, y, P[s].astype(np.int64), n_classes) for s in range(S)]
            acc = np.stack([a for a, _ in per_seed], axis=1)   # (b, S)
            f1 = np.stack([f for _, f in per_seed], axis=1)
            out[m]["acc"][start : start + b] = np.take_along_axis(acc, seed_idx, 1).mean(1)
            out[m]["macro_f1"][start : start + b] = np.take_along_axis(f1, seed_idx, 1).mean(1)
    return out


def point_estimates(y: np.ndarray, P: np.ndarray, n_classes: int) -> dict[str, np.ndarray]:
    """Per-seed metrics on the full test set (unweighted). Returns arrays of shape (n_seeds,)."""
    W = np.ones((1, len(y)), dtype=np.float32)
    acc, f1 = zip(*(_weighted_metrics(W, y, P[s].astype(np.int64), n_classes) for s in range(len(P))))
    return {"acc": np.concatenate(acc), "macro_f1": np.concatenate(f1)}


def percentile_ci(samples: np.ndarray, ci: float = 0.95) -> tuple[float, float]:
    a = (1 - ci) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)
