"""Deliverable 2: convex pipeline vs P4 on the same 91 actors (outer CV, same folds).

Reads results/outer_cv/pooled_preds.npz (scripts/11) and results/dl_outer/pooled_preds.npz
(scripts/13), aligns them clip by clip, and reports every method's metrics plus actor-bootstrap
95% CIs of the paired differences DL - product rule and DL - P3 (* = CI excludes 0).

    python scripts/14_compare_outer.py [--convex outer_cv] [--boot 1000]
"""
import numpy as np

from _common import markdown_table, results_dir, setup

from emocare.eval.metrics import bootstrap_methods, fold_mean_auroc, fold_mean_ece, nll, summarize, uar
from emocare.labels import classes


def extra(p):
    p.add_argument("--convex", default="outer_cv", help="results folder of the convex outer CV (e.g. outer_cv_cadj0)")
    p.add_argument("--boot", type=int, default=1000)


args, cfg = setup(__doc__, extra)
K, nb = len(classes(cfg)), cfg["p2"]["ece_bins"]
cv = np.load(results_dir(cfg, args.convex) / "pooled_preds.npz")
dl = np.load(results_dir(cfg, "dl_outer") / "pooled_preds.npz")
pos = {c: i for i, c in enumerate(dl["clip_ids"])}
missing = [c for c in cv["clip_ids"] if c not in pos]
if missing:
    raise SystemExit(f"{len(missing)} convex test clips have no DL prediction (different clip set or folds?)")
o = np.array([pos[c] for c in cv["clip_ids"]])
if not np.array_equal(dl["fold"][o], cv["fold"]):
    raise SystemExit("fold assignment differs between the convex and DL runs; both must use outer_folds.csv")

y, groups, dist, actors, fold = cv["y"], cv["groups"], cv["is_distress"], cv["actors"], cv["fold"]
P = {n: cv[f"P::{n}"] for n in ("audio only", "vision only", "product rule", "fixed-weight fusion", "P3 (rho=0)", "P3")}
R = {n: cv[f"r::{n}"] for n in P}
for n in ("DL", "DL (r > 0)"):
    P[n], R[n] = dl[f"P::{n}"][o], dl[f"r::{n}"][o]

nf = len(np.unique(fold))
rows = []
for n in P:
    s = summarize(P[n], y, groups, K, nb, alarm=R[n] > 0, is_distress=dist, score=R[n])
    rows.append({"method": n, "uar": s["uar"],
                 "uar_fold_std": float(np.std([uar(y[fold == k], P[n][fold == k].argmax(1), K) for k in range(nf)])),
                 "worst_age_band_acc": s["worst_age_band_acc"], "worst_condition_acc": s["worst_condition_acc"],
                 "ece_fold_mean": fold_mean_ece(P[n], y, fold, nb),
                 "nll_fold_mean": float(np.mean([nll(P[n][fold == k], y[fold == k]) for k in range(nf)])),
                 "far": s["far"], "miss": s["miss"], "auroc_fold_mean": fold_mean_auroc(dist, R[n], fold),
                 **{f"acc[{c}]": v for c, v in s["condition_acc"].items()}})
cols = ["method", "uar", "uar_fold_std", "worst_age_band_acc", "worst_condition_acc", "ece_fold_mean",
        "nll_fold_mean", "far", "miss", "auroc_fold_mean"]
md = (f"## Convex vs deep, outer {nf}-fold actor CV ({len(np.unique(actors))} actors, {len(y)} clips)\n\n"
      + markdown_table(rows, cols)
      + "\n### Accuracy per condition\n\n"
      + markdown_table(rows, ["method", *[c for c in rows[0] if c.startswith("acc[")]]))
if args.boot:
    stats = ["uar", "worst_age_band_acc", "worst_condition_acc", "ece", "far", "miss"]
    f = lambda lo, hi: f"[{lo:.3f}, {hi:.3f}]" + (" *" if lo > 0 or hi < 0 else "")  # noqa: E731
    diff_rows = []
    for ref in ("product rule", "P3"):
        sub = {n: (P[n], R[n]) for n in (ref, "DL", "DL (r > 0)")}
        ci = bootstrap_methods(sub, y, groups, dist, actors, reference=ref, B=args.boot, seed=cfg["seed"], folds=fold)
        diff_rows += [{"difference": f"{n} - {ref}", **{s: f(*ci[f"{n} - {ref}::{s}"]) for s in stats}}
                      for n in ("DL", "DL (r > 0)")]
    md += (f"\n### Paired differences (actor bootstrap, {args.boot} resamples; * = CI excludes 0)\n\n"
           + markdown_table(diff_rows, ["difference", *stats]))
outp = results_dir(cfg, "comparison") / f"outer_comparison_{args.convex}.md"
outp.write_text(md)
print(md)
print("written to", outp)
