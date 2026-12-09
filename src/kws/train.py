"""Shared training, random search, and final-run logic (resumable, so an interrupted
run only costs the trial or run in progress).

Every model plugs in through two callables:
    fit_fn(train_idx, hp, seed, frac) -> (model, info_dict)
    predict_fn(model, X) -> np.ndarray of labels
so all three models get the identical tuning budget, selection rule, and seeds.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import frac_key
from .evaluate import metrics, run_dir


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_configs(n: int, space: dict[str, list[float]], seed: int) -> list[dict[str, float]]:
    """n log-uniform draws over each [lo, hi] range in `space`."""
    rng = np.random.default_rng(seed)
    return [{k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in space.items()}
            for _ in range(n)]


@torch.no_grad()
def predict_torch(model, X: torch.Tensor, batch: int = 2048) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    return torch.cat([model(X[i : i + batch].to(dev).float()).argmax(1).cpu()
                      for i in range(0, len(X), batch)]).numpy()


def fit_torch(model, Xtr: torch.Tensor, ytr: torch.Tensor, Xval: torch.Tensor, yval: np.ndarray, *,
              lr: float, wd: float, epochs: int, batch_size: int, seed: int, device, augment=None):
    """AdamW + one-cycle schedule; keeps the epoch with the best validation macro-F1.
    `augment`, if given, is applied to each training batch only (never to validation)."""
    model.to(device)
    n = len(Xtr)
    drop_last = n > batch_size  # avoid size-1 BatchNorm batches
    steps = (n // batch_size if drop_last else 1) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    best_f1, best_state, best_epoch = -1.0, None, -1
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g).to(Xtr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            if drop_last and len(idx) < batch_size:
                break
            xb = Xtr[idx].to(device).float()
            if augment is not None:
                xb = augment(xb)
            loss = F.cross_entropy(model(xb), ytr[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        f1 = metrics(yval, predict_torch(model, Xval))["macro_f1"]
        if f1 > best_f1:
            best_f1, best_state, best_epoch = f1, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    return model, {"best_val_macro_f1": best_f1, "best_epoch": best_epoch}


# ---- experiment drivers ---------------------------------------------------------------

def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def tuning_path(cfg, model_name: str) -> Path:
    return cfg["paths"]["runs_dir"] / model_name / "tuning.json"


def run_tuning(cfg, model_name: str, space: dict, fit_fn, predict_fn, Xval, yval, subsets) -> dict:
    """Random search: cfg.tuning.n_trials configs per training fraction, selected on
    validation macro-F1, trained on the tune_seed subset."""
    path = tuning_path(cfg, model_name)
    state = json.loads(path.read_text()) if path.exists() else {}
    n = cfg["tuning"]["n_trials"]
    ts = cfg["tune_seed"]
    for fi, frac in enumerate(cfg["fractions"]):
        key = frac_key(frac)
        entry = state.setdefault(key, {"trials": []})
        configs = sample_configs(n, space, seed=ts * 100 + fi)
        for t in range(len(entry["trials"]), n):
            hp = configs[t]
            set_seed(ts)
            model, info = fit_fn(subsets[(ts, frac)], hp, ts, frac)
            score = metrics(yval, predict_fn(model, Xval))["macro_f1"]
            entry["trials"].append({"hp": hp, "val_macro_f1": score, **info})
            print(f"[{model_name} tune frac={key} {t + 1}/{n}] {hp} -> val macro-F1 {score:.4f}", flush=True)
            _dump(path, state)
        entry["best_hp"] = max(entry["trials"], key=lambda r: r["val_macro_f1"])["hp"]
        _dump(path, state)
    return state


def run_final(cfg, model_name: str, fit_fn, predict_fn, tests: dict, ytest, Xval, yval, subsets,
              save_model=None) -> None:
    """Retrain with the selected hyperparameters for every (fraction, seed) and save
    per-clip test predictions for every noise condition."""
    tuned = json.loads(tuning_path(cfg, model_name).read_text())
    for frac in cfg["fractions"]:
        hp = tuned[frac_key(frac)]["best_hp"]
        for seed in cfg["seeds"]:
            out = run_dir(cfg, model_name, frac, seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            set_seed(seed)
            model, info = fit_fn(subsets[(seed, frac)], hp, seed, frac)
            result = {"hp": hp, "n_train": int(len(subsets[(seed, frac)])), **info,
                      "val": metrics(yval, predict_fn(model, Xval)), "test": {}}
            for cond, Xt in tests.items():
                pred = predict_fn(model, Xt)
                np.save(out / f"preds_{cond}.npy", pred.astype(np.int16))
                result["test"][cond] = metrics(ytest, pred)
            if save_model:
                save_model(model, out, result)
            _dump(out / "done.json", result)
            print(f"[{model_name} final frac={frac:g} seed={seed}] "
                  + " ".join(f"{c}={m['acc']:.4f}" for c, m in result["test"].items()), flush=True)


def epochs_for(mcfg: dict, frac: float) -> int:
    ep = mcfg["epochs"]
    return int(ep[frac] if frac in ep else ep[frac_key(frac)])


def train_stats(X: torch.Tensor, idx: np.ndarray, dims) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean/std of the training subset only (no peeking at other data)."""
    sub = X[torch.as_tensor(idx, device=X.device)].float()
    return sub.mean(dim=dims), sub.std(dim=dims)
