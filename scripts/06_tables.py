"""Copy-paste-ready results tables (run after 05_analyze; CPU only, seconds).

Reads runs/analysis/summary.csv and differences.csv and writes runs/analysis/tables.html.
Open it in a browser, select all (Ctrl+A), copy, and paste into Google Docs or Word:
the tables keep their formatting. Rerun 05 and then 06 whenever new runs finish.
"""
import pandas as pd

from kws.config import MODELS, cli, conditions

cfg, _ = cli(__doc__)
out_dir = cfg["paths"]["runs_dir"] / "analysis"
summary = pd.read_csv(out_dir / "summary.csv")
diff_path = out_dir / "differences.csv"
try:
    diffs = pd.read_csv(diff_path)
except (FileNotFoundError, pd.errors.EmptyDataError):  # 05 writes an empty file until a pair is complete
    diffs = pd.DataFrame()

NAME = {"w2v2_head": "wav2vec2 + linear head", "cnn": "CNN (from scratch)", "logreg": "MFCC log-reg"}
COND = {c: "Clean" if c == "clean" else c.replace("snr", "") + " dB SNR" for c in conditions(cfg)}
METRIC = {"acc": ("Test accuracy (%)", 100, 1), "macro_f1": ("Test macro-F1", 1, 3)}
ci_pct = round(cfg["bootstrap"]["ci"] * 100)
n_seeds = len(cfg["seeds"])

TABLE = 'style="border-collapse:collapse;font-family:Arial;font-size:10pt;margin-bottom:6pt"'
CELL = 'style="border:1px solid #999;padding:3pt 6pt;text-align:{a};{x}"'


def cell(text, tag="td", align="center", extra=""):
    return f"<{tag} {CELL.format(a=align, x=extra)}>{text}</{tag}>"


def fmt(mean, std, lo, hi, scale, dp):
    m, s, l, h = (v * scale for v in (mean, std, lo, hi))
    return f"{m:.{dp}f} ± {s:.{dp}f}<br><span style=\"color:#555;font-size:8.5pt\">[{l:.{dp}f}, {h:.{dp}f}]</span>"


def frac_label(f):
    return f"{f:.0%}"


parts = [f"<h2 style=\"font-family:Arial\">keyword-ml results</h2>",
         f"<p style=\"font-family:Arial;font-size:10pt\">Each cell: mean ± standard deviation over {n_seeds} "
         f"training seeds, with the {ci_pct}% confidence interval in brackets (hierarchical bootstrap over test "
         f"speakers and seeds, {cfg['bootstrap']['n_boot']:,} resamples). Models without finished runs are omitted.</p>"]

for key, (title, scale, dp) in METRIC.items():
    rows = [cell("Model", "th", "left", "background:#eee") + cell("Training data", "th", extra="background:#eee")
            + "".join(cell(COND[c], "th", extra="background:#eee") for c in conditions(cfg))]
    for m in MODELS:
        sub = summary[summary.model == m]
        if sub.empty:
            continue
        for i, f in enumerate(cfg["fractions"]):
            r = sub[sub.fraction == f].set_index("condition")
            if r.empty:
                continue
            first = cell(f"<b>{NAME[m]}</b>" if i == 0 else "", align="left")
            vals = "".join(cell(fmt(r.at[c, f"{key}_mean"], r.at[c, f"{key}_std"], r.at[c, f"{key}_ci_lo"],
                                    r.at[c, f"{key}_ci_hi"], scale, dp)) if c in r.index else cell("–")
                           for c in conditions(cfg))
            rows.append(first + cell(frac_label(f)) + vals)
    parts.append(f"<h3 style=\"font-family:Arial\">{title}</h3><table {TABLE}>"
                 + "".join(f"<tr>{r}</tr>" for r in rows) + "</table>")

if len(diffs):
    for key, (title, scale, dp) in METRIC.items():
        unit = " points" if scale == 100 else ""
        rows = [cell("Comparison", "th", "left", "background:#eee") + cell("Training data", "th", extra="background:#eee")
                + "".join(cell(COND[c], "th", extra="background:#eee") for c in conditions(cfg))]
        for (a, b), sub in diffs.groupby(["a", "b"], sort=False):
            for i, f in enumerate(cfg["fractions"]):
                r = sub[sub.fraction == f].set_index("condition")
                if r.empty:
                    continue
                first = cell(f"<b>{NAME[a]} − {NAME[b]}</b>" if i == 0 else "", align="left")
                vals = ""
                for c in conditions(cfg):
                    if c not in r.index:
                        vals += cell("–")
                        continue
                    d, lo, hi = (r.at[c, k] * scale for k in (f"{key}_diff", f"{key}_ci_lo", f"{key}_ci_hi"))
                    sig = "" if lo <= 0 <= hi else " *"
                    vals += cell(f"{d:+.{dp}f}{sig}<br><span style=\"color:#555;font-size:8.5pt\">"
                                 f"[{lo:+.{dp}f}, {hi:+.{dp}f}]</span>")
                rows.append(first + cell(frac_label(f)) + vals)
        parts.append(f"<h3 style=\"font-family:Arial\">Paired difference in {title.lower()}{unit}</h3>"
                     f"<p style=\"font-family:Arial;font-size:9pt\">A − B, with paired {ci_pct}% bootstrap CI. "
                     f"* = CI excludes 0.</p><table {TABLE}>" + "".join(f"<tr>{r}</tr>" for r in rows) + "</table>")
else:
    parts.append("<p style=\"font-family:Arial;font-size:10pt;color:#555\">Paired differences appear once both "
                 "models in a pair (wav2vec2 vs CNN, CNN vs log-reg) have finished runs.</p>")

page = ("<!doctype html><html><head><meta charset=\"utf-8\"><title>keyword-ml results</title></head>"
        "<body style=\"background:#fff;color:#000\">" + "".join(parts) + "</body></html>")
(out_dir / "tables.html").write_text(page, encoding="utf-8")
print("wrote", out_dir / "tables.html", "- open it, Ctrl+A, copy, paste into Google Docs")
