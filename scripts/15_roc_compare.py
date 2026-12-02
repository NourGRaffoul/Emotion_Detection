"""Distress alarm: convex fusion vs deep model on the same 91 actors (outer CV).

One figure with the ROC curve (false-alarm rate vs miss rate) of the product rule, P3 and the deep
model, their operating points (r > 0 and the alpha-constrained thresholds), and a table of AUROCs
with actor-bootstrap 95% CIs plus the paired difference DL - product rule and DL - P3.
AUROC = mean of the per-fold AUROCs and curves = per-fold ROC curves averaged vertically: each fold's
model has its own offset and temperature, so ranking the pooled scores mixes folds on different scales.

    python scripts/15_roc_compare.py [--convex outer_cv] [--boot 1000]
Reads results/<convex>/pooled_preds.npz and results/dl_outer/pooled_preds.npz.
"""
import numpy as np
from sklearn.metrics import roc_curve

from _common import markdown_table, results_dir, setup

from emocare.eval.metrics import cluster_bootstrap, fold_mean_auroc
from emocare.eval.plots import SERIES, TEXT2, _save, _style


def extra(p):
    p.add_argument("--convex", default="outer_cv")
    p.add_argument("--boot", type=int, default=1000)


args, cfg = setup(__doc__, extra)
cv = np.load(results_dir(cfg, args.convex) / "pooled_preds.npz")
dl = np.load(results_dir(cfg, "dl_outer") / "pooled_preds.npz")
pos = {c: i for i, c in enumerate(dl["clip_ids"])}
o = np.array([pos[c] for c in cv["clip_ids"]])
if not np.array_equal(dl["fold"][o], cv["fold"]):
    raise SystemExit("fold assignment differs between the convex and DL runs; both must use outer_folds.csv")
y, actors, fold = cv["is_distress"].astype(bool), cv["actors"], cv["fold"]
scores = {"product rule": cv["r::product rule"], "P3": cv["r::P3"], "deep model": dl["r::DL (r > 0)"][o]}
points = {  # (NAME, SCORE, THRESHOLD): ALARM = SCORE > THRESHOLD
    "product rule (r > 0)": (cv["r::product rule"], 0.0),
    "P3 (constraint d, alpha=%.2g)" % cfg["p3"]["alpha"]: (cv["r::P3"], 0.0),
    "deep model (constraint d, alpha=%.2g)" % cfg["p3"]["alpha"]: (dl["r::DL"][o], 0.0),
}


def stat(idx):
    out = {n: fold_mean_auroc(y[idx], s[idx], fold[idx]) for n, s in scores.items()}
    out["deep model - product rule"] = out["deep model"] - out["product rule"]
    out["deep model - P3"] = out["deep model"] - out["P3"]
    return out


ci = cluster_bootstrap(stat, actors, B=args.boot, seed=cfg["seed"])
full = stat(np.arange(len(y)))
rows = [{"": k, "AUROC": round(full[k], 4), "95% CI": f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
         + (" *" if ("-" in k and (ci[k][0] > 0 or ci[k][1] < 0)) else "")} for k in full]
op_rows = []
for name, (s, t) in points.items():
    alarm = s > t
    op_rows.append({"operating point": name, "FAR": round(float(alarm[~y].mean()), 4),
                    "miss": round(float((~alarm[y]).mean()), 4)})
md = (f"## Distress alarm ROC: convex vs deep ({len(np.unique(actors))} actors, {len(y)} clips)\n\n"
      f"AUROC = mean of the {len(np.unique(fold))} per-fold AUROCs.\n\n"
      + markdown_table(rows, ["", "AUROC", "95% CI"]) + "\n" + markdown_table(op_rows, ["operating point", "FAR", "miss"]))

import matplotlib.pyplot as plt  # noqa: E402

GRID = np.linspace(0, 1, 501)


def mean_roc(s):
    """Miss rate at each false-alarm rate, averaged over folds (its area is the fold-mean AUROC)."""
    tprs = []
    for k in np.unique(fold):
        fpr, tpr, _ = roc_curve(y[fold == k], s[fold == k])
        tprs.append(np.interp(GRID, fpr, tpr))
    return 1 - np.mean(tprs, axis=0)


fig, ax = plt.subplots(figsize=(5.2, 4.2))
for k, (n, s) in enumerate(scores.items()):
    ax.plot(GRID, mean_roc(s), color=SERIES[k], linewidth=1.8, label=f"{n} (AUROC {full[n]:.3f})")
for k, (name, (s, t)) in enumerate(points.items()):
    alarm = s > t
    ax.plot(alarm[~y].mean(), (~alarm[y]).mean(), marker="o", markersize=8, color=SERIES[k],
            markeredgecolor="white", markeredgewidth=1.5, linestyle="none")
ax.annotate("curves and AUROC: per outer fold, averaged\ndots: operating points, pooled\n"
            "(r > 0 for the product rule; constraint (d), alpha = %.2g,\nfor P3 and the deep model)"
            % cfg["p3"]["alpha"],
            (0.98, 0.98), xycoords="axes fraction", ha="right", va="top", fontsize=7, color=TEXT2)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8, loc="center right")
_style(ax, "Distress alarm: convex fusion vs deep model", "false-alarm rate", "miss rate")
out = results_dir(cfg, "comparison")
_save(fig, out / "roc_convex_vs_dl.png")
(out / "roc_convex_vs_dl.md").write_text(md)
print(md)
