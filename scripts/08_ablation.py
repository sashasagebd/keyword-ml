"""Augmentation ablation analysis (CPU). Run after the ablation training run:
  python scripts/02_cnn.py --config configs/default.yaml --config configs/ablation_noaug.yaml

Compares cnn (augmented) with cnn_noaug using the same paired, hierarchical bootstrap as
05_analyze (test speakers x seeds, identical resamples for every model), and also reports
w2v2_head - cnn_noaug to show how augmentation changes the main comparison.
Outputs runs/analysis/ablation.csv and ablation.html (copy-paste tables).
"""
import pandas as pd

from kws.bootstrap import bootstrap_samples, percentile_ci, point_estimates
from kws.config import cli, conditions
from kws.data import load_meta, split_meta
from kws.evaluate import load_preds

cfg, _ = cli(__doc__)
bcfg = cfg["bootstrap"]
out_dir = cfg["paths"]["runs_dir"] / "analysis"
meta, words = load_meta(cfg)
test = split_meta(meta, "testing")
y, speakers = test.label.to_numpy(), test.speaker.to_numpy()
MODELS = ("cnn", "cnn_noaug", "w2v2_head")
PAIRS = [("cnn", "cnn_noaug"), ("w2v2_head", "cnn_noaug"), ("w2v2_head", "cnn")]
NAME = {"cnn": "CNN with augmentation", "cnn_noaug": "CNN without augmentation", "w2v2_head": "wav2vec2 + linear head"}

rows = []
for frac in cfg["fractions"]:
    for cond in conditions(cfg):
        preds = {m: p for m in MODELS if (p := load_preds(cfg, m, frac, cond)) is not None}
        if "cnn_noaug" not in preds:
            continue
        s = bootstrap_samples(y, speakers, preds, n_boot=bcfg["n_boot"], seed=bcfg["seed"], n_classes=len(words))
        pts = {m: point_estimates(y, P, len(words)) for m, P in preds.items()}
        for m in preds:
            rows.append({"kind": "model", "a": m, "b": "", "fraction": frac, "condition": cond,
                         **{f"{k}": pts[m][k].mean() for k in ("acc", "macro_f1")},
                         **{f"{k}_std": pts[m][k].std(ddof=1) for k in ("acc", "macro_f1")}})
        for a, b in PAIRS:
            r = {"kind": "diff", "a": a, "b": b, "fraction": frac, "condition": cond}
            for k in ("acc", "macro_f1"):
                d = s[a][k] - s[b][k]
                lo, hi = percentile_ci(d, bcfg["ci"])
                r |= {k: pts[a][k].mean() - pts[b][k].mean(), f"{k}_ci_lo": lo, f"{k}_ci_hi": hi}
            rows.append(r)
        print(f"frac={frac:g} {cond}: " + ", ".join(f"{m} {pts[m]['acc'].mean():.4f}" for m in preds), flush=True)
df = pd.DataFrame(rows)
df.to_csv(out_dir / "ablation.csv", index=False)

COND = {c: "Clean" if c == "clean" else c.replace("snr", "") + " dB SNR" for c in conditions(cfg)}
T = 'style="border-collapse:collapse;font-family:Arial;font-size:10pt;margin-bottom:6pt"'
C = 'style="border:1px solid #999;padding:3pt 6pt;text-align:{a};{x}"'
cell = lambda t, tag="td", a="center", x="": f"<{tag} {C.format(a=a, x=x)}>{t}</{tag}>"
head = cell("", "th", "left", "background:#eee") + cell("Training data", "th", x="background:#eee") + "".join(
    cell(COND[c], "th", x="background:#eee") for c in conditions(cfg))
html = ["<h2 style=\"font-family:Arial\">Augmentation ablation (CNN)</h2>",
        "<p style=\"font-family:Arial;font-size:10pt\">Both CNNs had the same 12-trial random search (the identical 12 "
        "hyperparameter settings), seeds and training subsets; only augmentation differs. Accuracy: mean ± std over 5 "
        f"seeds. Differences: A − B in percentage points with a paired {round(bcfg['ci'] * 100)}% bootstrap CI over test "
        "speakers and seeds; * = CI excludes 0.</p>"]
body = ""
for m in MODELS:
    for i, f in enumerate(sorted(df.fraction.unique())):
        s = df[(df.kind == "model") & (df.a == m) & (df.fraction == f)].set_index("condition")
        body += "<tr>" + cell(f"<b>{NAME[m]}</b>" if i == 0 else "", a="left") + cell(f"{f:.0%}") + "".join(
            cell(f"{s.at[c, 'acc'] * 100:.1f} ± {s.at[c, 'acc_std'] * 100:.1f}") for c in conditions(cfg)) + "</tr>"
html.append(f"<h3 style=\"font-family:Arial\">Test accuracy (%)</h3><table {T}><tr>{head}</tr>{body}</table>")
body = ""
for a, b in PAIRS:
    for i, f in enumerate(sorted(df.fraction.unique())):
        s = df[(df.kind == "diff") & (df.a == a) & (df.b == b) & (df.fraction == f)].set_index("condition")
        vals = ""
        for c in conditions(cfg):
            d, lo, hi = (s.at[c, k] * 100 for k in ("acc", "acc_ci_lo", "acc_ci_hi"))
            vals += cell(f"{d:+.1f}{'' if lo <= 0 <= hi else ' *'}<br><span style=\"color:#555;font-size:8.5pt\">"
                         f"[{lo:+.1f}, {hi:+.1f}]</span>")
        body += "<tr>" + cell(f"<b>{NAME[a]} − {NAME[b]}</b>" if i == 0 else "", a="left") + cell(f"{f:.0%}") + vals + "</tr>"
html.append(f"<h3 style=\"font-family:Arial\">Paired difference in test accuracy (points)</h3><table {T}><tr>{head}</tr>{body}</table>")
(out_dir / "ablation.html").write_text("<!doctype html><html><head><meta charset=\"utf-8\"><title>Augmentation ablation"
                                       "</title></head><body style=\"background:#fff;color:#000\">" + "".join(html)
                                       + "</body></html>", encoding="utf-8")
print(df[df.kind == "diff"][["a", "b", "fraction", "condition", "acc", "acc_ci_lo", "acc_ci_hi", "macro_f1",
                             "macro_f1_ci_lo", "macro_f1_ci_hi"]].round(4).to_string(index=False))
print("wrote ablation.csv and ablation.html to", out_dir)
