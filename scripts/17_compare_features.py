"""Hybrid, step 3: is the deep model's lead due to its FEATURES or to its FUSION HEAD?

The convex chain (P1 -> P2 -> P3, outer CV, same folds) was run on three feature sets:
    outer_cv              eGeMAPS audio + blendshape video   (hand-crafted; the main run)
    outer_cv_hybrid_wavlm WavLM audio   + blendshape video   (deep audio only)
    outer_cv_hybrid_deep  WavLM audio   + ResNet video       (exactly the deep model's frozen features)
Against the deep model (dl_outer), which uses the frozen WavLM + ResNet features too but a learned
non-convex cross-modal attention head:
    DL - convex(deep features)  = what the non-convex fusion head adds on the same features
    convex(deep) - convex(hand) = what the frozen deep features add inside the convex chain
Paired actor-bootstrap 95% CIs (* = excludes 0). Missing runs are skipped.

    python scripts/17_compare_features.py [--boot 1000]
Writes results/comparison/feature_sets.md
"""
import numpy as np

from _common import markdown_table, results_dir, setup

from emocare.eval.metrics import bootstrap_methods, cluster_bootstrap, fold_mean_auroc, fold_mean_ece, nll, summarize, uar
from emocare.labels import classes

RUNS = {"outer_cv": "eGeMAPS + blendshapes", "outer_cv_hybrid_wavlm": "WavLM + blendshapes",
        "outer_cv_hybrid_deep": "WavLM + ResNet"}
METHODS = ("audio only", "vision only", "product rule", "P3")

args, cfg = setup(__doc__, lambda p: p.add_argument("--boot", type=int, default=1000))
K, nb = len(classes(cfg)), cfg["p2"]["ece_bins"]

ref = None
P, R, feat_of = {}, {}, {}
for run, label in RUNS.items():
    f = results_dir(cfg, run) / "pooled_preds.npz"
    if not f.exists():
        print(f"skipping {run}: {f} not found")
        continue
    z = np.load(f)
    if ref is None:
        ref = z
        pos = None
    else:  # ALIGN TO THE FIRST RUN
        pos = {c: i for i, c in enumerate(z["clip_ids"])}
        if any(c not in pos for c in ref["clip_ids"]):
            raise SystemExit(f"{run} has a different clip set from {list(RUNS)[0]}")
    o = np.arange(len(z["y"])) if pos is None else np.array([pos[c] for c in ref["clip_ids"]])
    if not np.array_equal(z["fold"][o], ref["fold"]):
        raise SystemExit(f"{run}: different fold assignment (all runs must use outer_folds.csv)")
    for m in METHODS:
        n = f"{label}: {m}"
        P[n], R[n], feat_of[n] = z[f"P::{m}"][o], z[f"r::{m}"][o], label
if ref is None:
    raise SystemExit("no convex outer-CV results found")
dlf = results_dir(cfg, "dl_outer") / "pooled_preds.npz"
if dlf.exists():
    dl = np.load(dlf)
    pos = {c: i for i, c in enumerate(dl["clip_ids"])}
    o = np.array([pos[c] for c in ref["clip_ids"]])
    P["deep model"], R["deep model"] = dl["P::DL"][o], dl["r::DL"][o]
    P["deep model (r > 0)"], R["deep model (r > 0)"] = dl["P::DL (r > 0)"][o], dl["r::DL (r > 0)"][o]
else:
    print(f"no deep-model results at {dlf}: comparing the convex runs only")

y, groups, dist, actors, fold = ref["y"], ref["groups"], ref["is_distress"].astype(bool), ref["actors"], ref["fold"]
nf = len(np.unique(fold))
rows = []
for n in P:
    s = summarize(P[n], y, groups, K, nb, alarm=R[n] > 0, is_distress=dist, score=R[n])
    rows.append({"method": n, "uar": s["uar"],
                 "uar_fold_std": float(np.std([uar(y[fold == k], P[n][fold == k].argmax(1), K) for k in range(nf)])),
                 "worst_condition_acc": s["worst_condition_acc"], "worst_age_band_acc": s["worst_age_band_acc"],
                 "ece_fold_mean": fold_mean_ece(P[n], y, fold, nb),
                 "nll_fold_mean": float(np.mean([nll(P[n][fold == k], y[fold == k]) for k in range(nf)])),
                 "far": s["far"], "miss": s["miss"], "auroc_fold_mean": fold_mean_auroc(dist, R[n], fold),
                 **{f"acc[{c}]": v for c, v in s["condition_acc"].items()}})
cols = ["method", "uar", "uar_fold_std", "worst_condition_acc", "worst_age_band_acc", "ece_fold_mean",
        "nll_fold_mean", "far", "miss", "auroc_fold_mean"]
md = (f"## Convex chain on three feature sets vs the deep model (outer {nf}-fold actor CV, "
      f"{len(np.unique(actors))} actors, {len(y)} clips)\n\n" + markdown_table(rows, cols)
      + "\n### Accuracy per condition\n\n" + markdown_table(rows, ["method", *[c for c in rows[0] if c.startswith("acc[")]]))

# PAIRED DIFFERENCES
pairs = []
labels = [l for l in RUNS.values() if f"{l}: P3" in P]
base = labels[0]
for l in labels[1:]:
    for m in ("audio only", "vision only", "product rule", "P3"):
        pairs.append((f"{l}: {m}", f"{base}: {m}"))
if "deep model" in P:
    for l in labels:
        pairs += [("deep model", f"{l}: product rule"), ("deep model", f"{l}: P3")]
if args.boot and pairs:
    stats = ["uar", "worst_condition_acc", "worst_age_band_acc", "ece", "far", "miss"]
    fmt = lambda lo, hi: f"[{lo:.3f}, {hi:.3f}]" + (" *" if lo > 0 or hi < 0 else "")  # noqa: E731
    diff_rows = []
    for a, b in pairs:
        ci = bootstrap_methods({b: (P[b], R[b]), a: (P[a], R[a])}, y, groups, dist, actors,
                               reference=b, B=args.boot, seed=cfg["seed"], folds=fold)
        auc = cluster_bootstrap(lambda idx: {"d": fold_mean_auroc(dist[idx], R[a][idx], fold[idx])
                                             - fold_mean_auroc(dist[idx], R[b][idx], fold[idx])},
                                actors, B=args.boot, seed=cfg["seed"])["d"]
        diff_rows.append({"difference": f"{a}  -  {b}", **{s: fmt(*ci[f"{a} - {b}::{s}"]) for s in stats},
                          "auroc": fmt(*auc)})
    md += (f"\n### Paired differences (actor bootstrap, {args.boot} resamples; * = CI excludes 0)\n\n"
           + markdown_table(diff_rows, ["difference", *stats, "auroc"]))
outp = results_dir(cfg, "comparison") / "feature_sets.md"
outp.write_text(md)
print(md)
print("written to", outp)
