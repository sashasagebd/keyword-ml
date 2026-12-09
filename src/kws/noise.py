"""Background-noise mixing at a target SNR, with a fixed per-clip noise plan.

Every test clip gets one (noise file, offset) pair drawn once from `noise_seed`. The same
segment is reused at every SNR, so the noise levels differ only in loudness, and every
model is evaluated on byte-identical noisy audio.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .data import CLIP_LEN, NOISE_DIR, SAMPLE_RATE, to_float, to_int16


def load_noises(root: Path) -> dict[str, np.ndarray]:
    noises = {}
    for f in sorted((Path(root) / NOISE_DIR).glob("*.wav")):
        x, sr = sf.read(f, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"{f}: expected {SAMPLE_RATE} Hz, got {sr}")
        noises[f.stem] = x.mean(axis=1) if x.ndim > 1 else x
    if not noises:
        raise FileNotFoundError(f"no noise files in {Path(root) / NOISE_DIR}")
    return noises


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, eps: float = 1e-10) -> np.ndarray:
    """clean + g*noise with g chosen so 10*log10(P_clean / P_scaled_noise) == snr_db.
    Works on (..., T) arrays. Silent clips (P_clean ~ 0) get no noise added."""
    p_s = np.mean(clean**2, axis=-1, keepdims=True)
    p_n = np.mean(noise**2, axis=-1, keepdims=True)
    gain = np.sqrt(p_s / (np.maximum(p_n, eps) * 10 ** (snr_db / 10)))
    return clean + gain * noise


def make_noise_plan(n: int, noises: dict[str, np.ndarray], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = sorted(noises)
    which = rng.integers(len(names), size=n)
    starts = [int(rng.integers(0, len(noises[names[w]]) - CLIP_LEN + 1)) for w in which]
    return pd.DataFrame({"noise": [names[w] for w in which], "start": starts})


def make_noisy_set(clean_int16: np.ndarray, noises: dict[str, np.ndarray], plan: pd.DataFrame,
                   snr_db: float, chunk: int = 2048) -> np.ndarray:
    out = np.empty_like(clean_int16)
    for i in range(0, len(clean_int16), chunk):
        sl = slice(i, i + chunk)
        clean = to_float(np.asarray(clean_int16[sl]))
        seg = np.stack([noises[n][s : s + CLIP_LEN] for n, s in zip(plan["noise"].iloc[sl], plan["start"].iloc[sl])])
        out[sl] = to_int16(mix_at_snr(clean, seg, snr_db))  # clipping at 0 dB is rare and realistic
    return out
