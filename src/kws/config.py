"""Config loading, paths and device selection."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("logreg", "cnn", "w2v2_head")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(paths: list[str | Path]) -> dict:
    cfg: dict = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for k, v in cfg["paths"].items():
        p = Path(v)
        cfg["paths"][k] = p if p.is_absolute() else ROOT / p
    return cfg


def cli(description: str, extra_args=None) -> tuple[dict, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", action="append", default=None,
                        help="YAML config; repeat to layer overrides (default: configs/default.yaml)")
    if extra_args:
        extra_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config or [ROOT / "configs" / "default.yaml"])
    return cfg, args


def finish() -> None:
    """Call at the very end of a GPU script, after every result file has been written.

    On ROCm for Windows (AMD), the Python process can hang forever during interpreter
    shutdown after heavy GPU use. All outputs are already saved by then, so we flush and
    exit immediately. On CUDA or CPU this does nothing and the script exits normally.
    """
    import os
    import sys

    import torch

    if torch.version.hip is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def get_device(cfg: dict):
    import torch

    want = cfg.get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def conditions(cfg: dict) -> list[str]:
    """Test conditions: clean plus one per SNR, e.g. ['clean', 'snr20', 'snr10', 'snr0']."""
    return ["clean"] + [f"snr{s}" for s in cfg["snrs_db"]]


def frac_key(frac: float) -> str:
    return f"{frac:g}"
