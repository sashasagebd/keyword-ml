"""Tables, bootstrap CIs, and figures from saved per-clip predictions (CPU, no GPU).

Outputs in runs/analysis/:
  summary.csv      model x fraction x condition: mean/std over seeds + 95% CI (acc, macro-F1)
  differences.csv  paired differences (A - B) with 95% CI and P(A > B) across resamples
  acc_vs_data.png, acc_vs_snr.png (all sizes), acc_vs_snr_{1,10,100}pct.png (one per size)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kws.bootstrap import bootstrap_samples, percentile_ci, point_estimates
from kws.config import MODELS, cli, conditions
from kws.data import load_meta, split_meta
from kws.evaluate import load_preds

cfg, _ = cli(__doc__)
bcfg = cfg["bootstrap"]
out_dir = cfg["paths"]["runs_dir"] / "analysis"
out_dir.mkdir(parents=True, exist_ok=True)

meta, words = load_meta(cfg)
test = split_meta(meta, "testing")
y, speakers = test.label.to_numpy(), test.speaker.to_numpy()
METRICS = ("acc", "macro_f1")

summary, diffs = [], []
for frac in cfg["fractions"]:
    for cond in conditions(cfg):
        preds = {m: p for m in MODELS if (p := load_preds(cfg, m, frac, cond)) is not None}
        if not preds:
            continue
        samples = bootstrap_samples(y, speakers, preds, n_boot=bcfg["n_boot"], seed=bcfg["seed"],
                                    n_classes=len(words))
        points = {m: point_estimates(y, P, len(words)) for m, P in preds.items()}
        for m in preds:
            row = {"model": m, "fraction": frac, "condition": cond}
            for k in METRICS:
                lo, hi = percentile_ci(samples[m][k], bcfg["ci"])
                row |= {f"{k}_mean": points[m][k].mean(), f"{k}_std": points[m][k].std(ddof=1),
                        f"{k}_ci_lo": lo, f"{k}_ci_hi": hi}
            summary.append(row)
        for a, b in bcfg["pairs"]:
            if a in preds and b in preds:
                row = {"a": a, "b": b, "fraction": frac, "condition": cond}
                for k in METRICS:
                    d = samples[a][k] - samples[b][k]
                    lo, hi = percentile_ci(d, bcfg["ci"])
                    row |= {f"{k}_diff": points[a][k].mean() - points[b][k].mean(),
                            f"{k}_ci_lo": lo, f"{k}_ci_hi": hi, f"{k}_p_a_better": float((d > 0).mean())}
                diffs.append(row)
        print(f"frac={frac:g} {cond}: " + ", ".join(f"{m} {points[m]['acc'].mean():.4f}" for m in preds), flush=True)

summary = pd.DataFrame(summary)
diffs = pd.DataFrame(diffs)
summary.to_csv(out_dir / "summary.csv", index=False)
diffs.to_csv(out_dir / "differences.csv", index=False)
print(diffs.to_string(index=False) if len(diffs) else "no paired comparisons available yet")

# ---- figures (reference palette, slots 1-3 in fixed order; validated light mode) -------
COLOR = {"w2v2_head": "#2a78d6", "cnn": "#eb6834", "logreg": "#1baf7a"}
MARKER = {"w2v2_head": "o", "cnn": "s", "logreg": "^"}
LINESTYLE = {"w2v2_head": "-", "cnn": "--", "logreg": ":"}  # distinct in grayscale too
LABEL = {"w2v2_head": "wav2vec2 + linear", "cnn": "CNN (scratch)", "logreg": "MFCC log-reg"}
INK, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def spread(ys: dict, min_gap: float) -> dict:
    """Nudge label heights apart (keeping their order) so no two are closer than min_gap."""
    order = sorted(ys, key=ys.get)
    pos = [ys[k] for k in order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (sum(ys[k] for k in order) - sum(pos)) / len(pos)  # re-centre on the true values
    return {k: p + shift for k, p in zip(order, pos)}


def draw(ax, sub, x, xvals, metric="acc", min_gap=0.05):
    ends = {}
    for m in [m for m in MODELS[::-1] if m in set(sub.model)]:
        s = sub[sub.model == m].set_index(x).loc[xvals]
        ax.fill_between(range(len(xvals)), s[f"{metric}_ci_lo"], s[f"{metric}_ci_hi"], color=COLOR[m], alpha=0.15, lw=0)
        ax.plot(range(len(xvals)), s[f"{metric}_mean"], color=COLOR[m], lw=2, ls=LINESTYLE[m], marker=MARKER[m], ms=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABEL[m])
        ends[m] = s[f"{metric}_mean"].iloc[-1]
    for m, y in spread(ends, min_gap).items():  # direct labels, de-overlapped
        ax.annotate(LABEL[m], (len(xvals) - 1, ends[m]), xytext=(len(xvals) - 1 + 0.12, y), textcoords="data",
                    va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(xvals)))
    ax.set_xlim(-0.2, len(xvals) - 1 + 0.9)  # room for direct labels on the right


def top_legend(fig):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    order = [labels.index(LABEL[m]) for m in MODELS if LABEL[m] in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.01, 0.93), ncol=3, frameon=False, fontsize=9)


if len(summary):
    fr = cfg["fractions"]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    draw(ax, summary[summary.condition == "clean"], "fraction", fr)
    ax.set_xticklabels([f"{f:.0%}" for f in fr])
    ax.set_xlabel("training data used")
    ax.set_ylabel("test accuracy (clean)")
    fig.suptitle("Accuracy vs. training data (seed mean, 95% CI)", x=0.01, ha="left", fontsize=11)
    top_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "acc_vs_data.png", dpi=200)

    conds = conditions(cfg)
    fig, axes = plt.subplots(1, len(fr), figsize=(max(6.5, 4.2 * len(fr)), 4.4), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), fr):
        draw(ax, summary[summary.fraction == f], "condition", conds)
        ax.set_xticklabels(["clean" if c == "clean" else c.replace("snr", "") + " dB" for c in conds])
        ax.set_title(f"{f:.0%} training data", loc="left", fontsize=10)
        ax.set_xlabel("test SNR")
    np.atleast_1d(axes)[0].set_ylabel("test accuracy")
    fig.suptitle("Accuracy under background noise (seed mean, 95% CI)", x=0.01, ha="left", fontsize=11)
    top_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "acc_vs_snr.png", dpi=200)

    for f in fr:  # one standalone figure per training size, same style as the combined one
        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        draw(ax, summary[summary.fraction == f], "condition", conds)
        ax.set_xticklabels(["clean" if c == "clean" else c.replace("snr", "") + " dB" for c in conds])
        ax.set_xlabel("test SNR")
        ax.set_ylabel("test accuracy")
        ax.set_ylim(0, 1)
        fig.suptitle(f"Accuracy under background noise, {f:.0%} training data (seed mean, 95% CI)",
                     x=0.01, ha="left", fontsize=11)
        top_legend(fig)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(out_dir / f"acc_vs_snr_{f:.0%}.png".replace("%", "pct"), dpi=200)
    print("figures written to", out_dir)
