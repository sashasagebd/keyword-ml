"""Linear head on cached frozen wav2vec2 embeddings (same tuning budget and
seeds as the CNN). Usage: python scripts/04_w2v2_head.py [--stage tune|final|all]
"""
import json

import numpy as np
import torch

from kws.config import cli, conditions, finish, get_device
from kws.data import load_meta, load_subsets, split_meta
from kws.models import LinearHead, count_params
from kws.train import epochs_for, fit_torch, predict_torch, run_final, run_tuning, train_stats

cfg, args = cli(__doc__, lambda p: p.add_argument("--stage", choices=["tune", "final", "all"], default="all"))
device = get_device(cfg)
mcfg = cfg["w2v2_head"]
feat_dir = cfg["paths"]["cache_dir"] / "features"


def emb(name):
    return torch.from_numpy(np.load(feat_dir / f"w2v2_{name}.npy")).to(device)


meta, _ = load_meta(cfg)
y_tr = torch.from_numpy(split_meta(meta, "training").label.to_numpy()).to(device)
y_val = split_meta(meta, "validation").label.to_numpy()
y_test = split_meta(meta, "testing").label.to_numpy()
X_tr, X_val = emb("train"), emb("val")
tests = {c: emb(f"test_{c}") for c in conditions(cfg)}
subsets = load_subsets(cfg)


def fit_fn(idx, hp, seed, frac):
    mean, std = train_stats(X_tr, idx, dims=0)  # (13, 768)
    model = LinearHead(mean, std, layer=mcfg["layer"])
    it = torch.as_tensor(idx, device=device)
    return fit_torch(model, X_tr[it], y_tr[it], X_val, y_val, lr=hp["lr"], wd=hp["wd"],
                     epochs=epochs_for(mcfg, frac), batch_size=mcfg["batch_size"], seed=seed, device=device)


def save_model(model, out, result):
    torch.save(model.state_dict(), out / "model.pt")
    if model.layer_weights() is not None:
        (out / "layer_weights.json").write_text(json.dumps(model.layer_weights()))


print(f"Linear head trainable parameters: {count_params(LinearHead(torch.zeros(13, 768), torch.ones(13, 768), layer=mcfg['layer'])):,}")
if args.stage in ("tune", "all"):
    run_tuning(cfg, "w2v2_head", mcfg["space"], fit_fn, predict_torch, X_val, y_val, subsets)
if args.stage in ("final", "all"):
    run_final(cfg, "w2v2_head", fit_fn, predict_torch, tests, y_test, X_val, y_val, subsets, save_model)

finish()  # see kws.config.finish: avoids a ROCm-on-Windows hang at interpreter exit
