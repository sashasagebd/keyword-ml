"""Floor baseline: time-averaged MFCCs + multinomial logistic regression (CPU is fine).

Same protocol as the other models: n_trials random-search configs (over C, the inverse of
weight decay) per training fraction, chosen on validation macro-F1, then one run per seed.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kws.config import cli, conditions, get_device
from kws.data import load_meta, load_subsets, load_wavs, split_meta
from kws.features import compute_mfcc_mean
from kws.train import run_final, run_tuning

cfg, _ = cli(__doc__)
device = get_device(cfg)
mcfg = cfg["logreg"]
feat_dir = cfg["paths"]["cache_dir"] / "features"
feat_dir.mkdir(exist_ok=True)


def mfcc(name):
    path = feat_dir / f"mfcc_{name}.npy"
    if not path.exists():
        np.save(path, compute_mfcc_mean(load_wavs(cfg, name), device, n_mfcc=mcfg["n_mfcc"]))
    return np.load(path)


meta, _ = load_meta(cfg)
y_tr = split_meta(meta, "training").label.to_numpy()
y_val = split_meta(meta, "validation").label.to_numpy()
y_test = split_meta(meta, "testing").label.to_numpy()
X_tr, X_val = mfcc("train"), mfcc("val")
tests = {c: mfcc(f"test_{c}") for c in conditions(cfg)}
subsets = load_subsets(cfg)


def fit_fn(idx, hp, seed, frac):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], max_iter=3000))
    clf.fit(X_tr[idx], y_tr[idx])
    return clf, {}


def predict_fn(clf, X):
    return clf.predict(X)


run_tuning(cfg, "logreg", mcfg["space"], fit_fn, predict_fn, X_val, y_val, subsets)
run_final(cfg, "logreg", fit_fn, predict_fn, tests, y_test, X_val, y_val, subsets)
