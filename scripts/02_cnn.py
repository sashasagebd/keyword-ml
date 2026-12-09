"""Strong baseline: CNN trained from scratch on log-mel spectrograms.

Log-mels are computed once and cached; all features are held on the GPU (~1 GB fp16).
Usage: python scripts/02_cnn.py [--stage tune|final|all]
"""
import numpy as np
import torch

from kws.augment import LogMelAugment
from kws.config import cli, conditions, finish, get_device
from kws.data import load_meta, load_subsets, load_wavs, split_meta
from kws.features import compute_logmel
from kws.models import KWSCNN, count_params
from kws.train import epochs_for, fit_torch, predict_torch, run_final, run_tuning, train_stats

cfg, args = cli(__doc__, lambda p: p.add_argument("--stage", choices=["tune", "final", "all"], default="all"))
device = get_device(cfg)
mcfg = cfg["cnn"]
feat_dir = cfg["paths"]["cache_dir"] / "features"
feat_dir.mkdir(exist_ok=True)


def logmel(name):
    path = feat_dir / f"logmel_{name}.npy"
    if not path.exists():
        np.save(path, compute_logmel(load_wavs(cfg, name), device))
    return torch.from_numpy(np.load(path)).to(device)


meta, _ = load_meta(cfg)
y_tr = torch.from_numpy(split_meta(meta, "training").label.to_numpy()).to(device)
y_val = split_meta(meta, "validation").label.to_numpy()
y_test = split_meta(meta, "testing").label.to_numpy()
X_tr, X_val = logmel("train"), logmel("val")
tests = {c: logmel(f"test_{c}") for c in conditions(cfg)}
subsets = load_subsets(cfg)


aug_cfg = mcfg.get("augment") or {}
run_name = mcfg.get("run_name", "cnn")  # e.g. "cnn_noaug" for the augmentation ablation


def fit_fn(idx, hp, seed, frac):
    mean, std = train_stats(X_tr, idx, dims=(0, 2))  # per-mel-bin stats, shape (40,)
    model = KWSCNN(mean[:, None], std[:, None])
    augment = LogMelAugment(mean[:, None], **{k: v for k, v in aug_cfg.items() if k != "enabled"}) \
        if aug_cfg.get("enabled") else None
    it = torch.as_tensor(idx, device=device)
    model, info = fit_torch(model, X_tr[it], y_tr[it], X_val, y_val, lr=hp["lr"], wd=hp["wd"],
                            epochs=epochs_for(mcfg, frac), batch_size=mcfg["batch_size"], seed=seed,
                            device=device, augment=augment)
    return model, {**info, "augment": aug_cfg}  # recorded in tuning.json and every done.json


def save_model(model, out, result):
    torch.save(model.state_dict(), out / "model.pt")


print(f"CNN parameters: {count_params(KWSCNN(torch.zeros(40, 1), torch.ones(40, 1))):,}")
if args.stage in ("tune", "all"):
    run_tuning(cfg, run_name, mcfg["space"], fit_fn, predict_torch, X_val, y_val, subsets)
if args.stage in ("final", "all"):
    run_final(cfg, run_name, fit_fn, predict_torch, tests, y_test, X_val, y_val, subsets, save_model)

finish()  # see kws.config.finish: avoids a ROCm-on-Windows hang at interpreter exit
