"""Error analysis from saved per-clip predictions (CPU only, seconds).

Outputs in runs/analysis/:
  per_word_f1.csv            model x fraction x condition x word: F1 mean/std over seeds, support
  confusion_<model>_<pct>_snr0.png   row-normalised confusion matrix at 0 dB (summed over seeds)
  top_confusions.csv         largest off-diagonal confusions at 0 dB (share of the true word's clips)
  errors.html                copy-paste tables: best/worst words, top confusions, prediction collapse
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score

from kws.config import MODELS, cli, conditions
from kws.data import load_meta, split_meta
from kws.evaluate import load_preds

cfg, _ = cli(__doc__)
out_dir = cfg["paths"]["runs_dir"] / "analysis"
out_dir.mkdir(parents=True, exist_ok=True)
meta, words = load_meta(cfg)
y = split_meta(meta, "testing").label.to_numpy()
K = len(words)
support = np.bincount(y, minlength=K)
NAME = {"w2v2_head": "wav2vec2 + linear head", "cnn": "CNN (from scratch)", "logreg": "MFCC log-reg"}
COND = {c: "clean" if c == "clean" else c.replace("snr", "") + " dB" for c in conditions(cfg)}
N_SHOW = 5

# ---- per-word F1 -------------------------------------------------------------------------
rows, preds_cache = [], {}
for m in MODELS:
    for f in cfg["fractions"]:
        for c in conditions(cfg):
            P = load_preds(cfg, m, f, c)
            if P is None:
                continue
            preds_cache[(m, f, c)] = P
            F = np.stack([f1_score(y, p, labels=range(K), average=None, zero_division=0) for p in P])
            for k, w in enumerate(words):
                rows.append({"model": m, "fraction": f, "condition": c, "word": w,
                             "f1_mean": F[:, k].mean(), "f1_std": F[:, k].std(ddof=1), "support": int(support[k])})
pw = pd.DataFrame(rows)
pw.to_csv(out_dir / "per_word_f1.csv", index=False)

# ---- confusion matrices at 0 dB ------------------------------------------------------------
# Sequential single-hue ramp (reference palette, blue 100 -> 700) starting at the surface, so 0 recedes.
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#898781"
CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 8})
cm_models = [m for m in ("cnn", "w2v2_head") if m in MODELS]
conf_rows, collapse_rows = [], []
for m in cm_models:
    for f in cfg["fractions"]:
        P = preds_cache.get((m, f, "snr0"))
        if P is None:
            continue
        C = sum(confusion_matrix(y, p, labels=range(K)) for p in P).astype(float)  # summed over seeds
        R = C / C.sum(axis=1, keepdims=True)                                        # row share = recall
        off = R.copy()
        np.fill_diagonal(off, 0)
        for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:10], off.shape)):
            conf_rows.append({"model": m, "fraction": f, "true": words[i], "predicted": words[j],
                              "share_of_true": off[i, j]})
        pred_share = C.sum(axis=0) / C.sum()
        for j in np.argsort(-pred_share)[:3]:
            collapse_rows.append({"model": m, "fraction": f, "predicted": words[j], "share_of_all": pred_share[j],
                                  "expected_share": support[j] / support.sum()})

        fig, ax = plt.subplots(figsize=(7.6, 6.8))
        im = ax.imshow(R, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(K), words, rotation=90)
        ax.set_yticks(range(K), words)
        ax.set_xlabel("predicted word")
        ax.set_ylabel("true word")
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("share of the true word's clips (row-normalised)")
        cb.outline.set_visible(False)
        fig.suptitle(f"Confusion matrix at 0 dB SNR: {NAME[m]}, {f:.0%} training data "
                     f"(summed over {len(P)} seeds)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_dir / f"confusion_{m}_{f:.0%}_snr0.png".replace("%", "pct"), dpi=200)
        plt.close(fig)
conf = pd.DataFrame(conf_rows)
conf.to_csv(out_dir / "top_confusions.csv", index=False)
collapse = pd.DataFrame(collapse_rows)

# ---- copy-paste tables ---------------------------------------------------------------------
T = 'style="border-collapse:collapse;font-family:Arial;font-size:10pt;margin-bottom:6pt"'
CELL = 'style="border:1px solid #999;padding:3pt 6pt;text-align:{a};{x}"'


def cell(t, tag="td", a="center", x=""):
    return f"<{tag} {CELL.format(a=a, x=x)}>{t}</{tag}>"


def table(head, body):
    h = "".join(cell(t, "th", "left" if i == 0 else "center", "background:#eee") for i, t in enumerate(head))
    return f"<table {T}><tr>{h}</tr>" + "".join(
        "<tr>" + "".join(cell(v, a="left" if i == 0 else "center") for i, v in enumerate(r)) + "</tr>" for r in body
    ) + "</table>"


html = ["<h2 style=\"font-family:Arial\">Error analysis</h2>",
        "<p style=\"font-family:Arial;font-size:10pt\">Per-word F1 is the mean ± std over the 5 seeds. "
        "Confusion shares are pooled over the 5 seeds: the % of a true word's test clips predicted as another word.</p>"]
for f in cfg["fractions"]:
    for c in ("clean", "snr0"):
        body = []
        for m in cm_models:
            s = pw[(pw.model == m) & (pw.fraction == f) & (pw.condition == c)].sort_values("f1_mean")
            if s.empty:
                continue
            fmt = lambda r: f"{r.word} ({r.f1_mean:.2f} ± {r.f1_std:.2f})"
            best = ", ".join(fmt(r) for r in s.iloc[::-1][:N_SHOW].itertuples())
            worst = ", ".join(fmt(r) for r in s.iloc[:N_SHOW].itertuples())
            body.append([NAME[m], best, worst])
        if body:
            html.append(f"<h3 style=\"font-family:Arial\">Best and worst {N_SHOW} words by F1: "
                        f"{f:.0%} training data, {COND[c]}</h3>"
                        + table(["Model", f"Best {N_SHOW}", f"Worst {N_SHOW}"], body))
if len(conf):
    for (m, f), s in conf.groupby(["model", "fraction"], sort=False):
        body = [[f"{r.true} → {r.predicted}", f"{r.share_of_true:.0%}"] for r in s.head(5).itertuples()]
        html.append(f"<h3 style=\"font-family:Arial\">Top confusions at 0 dB: {NAME[m]}, {f:.0%} training data</h3>"
                    + table(["True → predicted", "Share of true word's clips"], body))
    body = [[NAME[r.model], f"{r.fraction:.0%}", r.predicted, f"{r.share_of_all:.1%}", f"{r.expected_share:.1%}"]
            for r in collapse.itertuples()]
    html.append("<h3 style=\"font-family:Arial\">Most-predicted words at 0 dB (prediction collapse check)</h3>"
                + table(["Model", "Training data", "Predicted word", "Share of all predictions",
                         "Share expected (true frequency)"], body))
(out_dir / "errors.html").write_text("<!doctype html><html><head><meta charset=\"utf-8\"><title>Error analysis"
                                     "</title></head><body style=\"background:#fff;color:#000\">" + "".join(html)
                                     + "</body></html>", encoding="utf-8")

# ---- console summary -----------------------------------------------------------------------
for f in cfg["fractions"]:
    for c in ("clean", "snr0"):
        for m in cm_models:
            s = pw[(pw.model == m) & (pw.fraction == f) & (pw.condition == c)].sort_values("f1_mean")
            if len(s):
                print(f"{m:9s} {f:>4g} {c:5s} worst: " + ", ".join(f"{r.word} {r.f1_mean:.2f}" for r in s.head(N_SHOW).itertuples())
                      + " | best: " + ", ".join(f"{r.word} {r.f1_mean:.2f}" for r in s.tail(N_SHOW)[::-1].itertuples()))
print(conf.groupby(["model", "fraction"]).head(5).to_string(index=False))
print(collapse.to_string(index=False))
print("wrote per_word_f1.csv, top_confusions.csv, confusion_*_snr0.png, errors.html to", out_dir)
