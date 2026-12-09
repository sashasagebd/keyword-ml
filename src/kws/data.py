"""Speech Commands V2: official splits, waveform caching, and nested training subsets.

Splits come from the dataset's own validation_list.txt / testing_list.txt (the same
lists torchaudio's SPEECHCOMMANDS uses); everything else outside _background_noise_ is
training. Reading the lists directly avoids depending on torchaudio's audio I/O backend.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

SAMPLE_RATE = 16_000
CLIP_LEN = SAMPLE_RATE  # 1 s
NOISE_DIR = "_background_noise_"
SPLITS = {"training": "train", "validation": "val", "testing": "test_clean"}


def list_words(root: Path) -> list[str]:
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith("_"))


def speaker_of(relpath: str) -> str:
    return Path(relpath).name.split("_nohash_")[0]


def build_metadata(root: Path) -> tuple[pd.DataFrame, list[str]]:
    root = Path(root)
    words = list_words(root)
    w2i = {w: i for i, w in enumerate(words)}
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    rows = []
    for w in words:
        for f in sorted((root / w).glob("*.wav")):
            rel = f"{w}/{f.name}"
            split = "validation" if rel in val else "testing" if rel in test else "training"
            rows.append((rel, w, w2i[w], speaker_of(rel), split))
    meta = pd.DataFrame(rows, columns=["path", "word", "label", "speaker", "split"])
    return meta, words


def load_waveform(path: Path) -> np.ndarray:
    """Read one clip as int16, zero-padded / trimmed to exactly 1 s."""
    x, sr = sf.read(path, dtype="int16")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sr}")
    out = np.zeros(CLIP_LEN, dtype=np.int16)
    out[: min(len(x), CLIP_LEN)] = x[:CLIP_LEN]
    return out


def load_waveforms(root: Path, relpaths) -> np.ndarray:
    relpaths = list(relpaths)
    out = np.empty((len(relpaths), CLIP_LEN), dtype=np.int16)
    for i, rel in enumerate(tqdm(relpaths, desc="reading wavs", mininterval=5)):
        out[i] = load_waveform(Path(root) / rel)
    return out


def to_float(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 32768.0


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, -1.0, 32767 / 32768) * 32768).astype(np.int16)


def make_subsets(labels: np.ndarray, fractions, seed: int) -> dict[float, np.ndarray]:
    """Stratified, nested subsets: smaller fractions are prefixes of the same per-class
    permutation, so 1% is inside 10% is inside 100% for a given seed."""
    rng = np.random.default_rng(seed)
    picked: dict[float, list[np.ndarray]] = {f: [] for f in fractions}
    for c in np.unique(labels):
        perm = rng.permutation(np.flatnonzero(labels == c))
        for f in fractions:
            k = max(1, int(round(f * len(perm))))
            picked[f].append(perm[:k])
    return {f: np.sort(np.concatenate(v)) for f, v in picked.items()}


# ---- cache access ---------------------------------------------------------------------

def wav_path(cfg, name: str) -> Path:
    return cfg["paths"]["cache_dir"] / f"wav_{name}.npy"


def load_meta(cfg) -> tuple[pd.DataFrame, list[str]]:
    cache = cfg["paths"]["cache_dir"]
    meta = pd.read_csv(cache / "meta.csv")
    words = json.loads((cache / "words.json").read_text())
    return meta, words


def split_meta(meta: pd.DataFrame, split: str) -> pd.DataFrame:
    return meta[meta["split"] == split].reset_index(drop=True)


def load_wavs(cfg, name: str) -> np.ndarray:
    return np.load(wav_path(cfg, name), mmap_mode="r")


def subsets_key(seed: int, frac: float) -> str:
    return f"s{seed}_f{frac:g}"


def load_subsets(cfg) -> dict[tuple[int, float], np.ndarray]:
    z = np.load(cfg["paths"]["cache_dir"] / "subsets.npz")
    out = {}
    for seed in [cfg["tune_seed"], *cfg["seeds"]]:
        for f in cfg["fractions"]:
            out[(seed, f)] = z[subsets_key(seed, f)]
    return out
