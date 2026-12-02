"""Outer actor-level cross-validation of the whole convex chain (more statistical power).

With one fixed split, every method is tested on ~17 actors and the 95% CIs are too wide to
separate the fusion methods. Here the actors are dealt into 5 stratified folds (age band x sex);
for each fold k:
    test  = fold k actors
    train / cal = the other actors, split like splits.fractions
    P1 on train -> P2 on cal -> gamma by CV on cal -> fusion methods fitted on cal -> predict test
so every actor is tested exactly once. Results are pooled over all 91 actors, with an
actor-level bootstrap. The fold assignment is saved to data/interim/outer_folds.csv so the
deep model can be evaluated on exactly the same folds.

Resumable: each finished fold is saved; rerunning skips it (--fresh to redo all).
P1+P2 per fold are cached in data/interim/p1_cache (they do not depend on P3 or the grouping),
so P3 ablations with --tag take ~1 min per fold:

    python scripts/11_outer_cv.py [--folds 5] [--boot 1000] [--fresh]
    python scripts/11_outer_cv.py --tag cadj0 --set p3.C_adj=0
    python scripts/11_outer_cv.py --tag cond_groups --set "conditions.groups_by=[condition]"

Note: babble talkers were drawn per *original* split at index time, so a training clip's
background babble can contain a voice from a test actor of another fold. It is low-level noise,
not the labelled speech, so the leak is negligible; mention it if you report these numbers.
"""
import hashlib
import json
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import roc_curve

from _common import MODALITIES, markdown_table, results_dir, setup

from emocare.config import path
from emocare.convex.data import assemble, load_features
from emocare.convex.p3_fusion import P3Params, RobustFusion, select_gamma
from emocare.convex.pipeline import fit_p1, fit_p2, fusion_data, logits_for
from emocare.data.index import load_index
from emocare.data.splits import outer_folds
from emocare.eval.metrics import bootstrap_methods, ece, fold_mean_auroc, fold_mean_ece, nll, summarize, uar
from emocare.eval.plots import group_bars, tradeoff
from emocare.io import save_json
from emocare.labels import classes


def extra(p):
    p.add_argument("--tag", default="", help="write to results/outer_cv_<tag> (for P3 ablations)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--fresh", action="store_true", help="ignore finished folds and recompute everything")


args, cfg = setup(__doc__, extra)
K, nb = len(classes(cfg)), cfg["p2"]["ece_bins"]
out = results_dir(cfg, f"outer_cv_{args.tag}" if args.tag else "outer_cv")


def p1_key(fk) -> str:
    """Cache key: everything P1/P2 depend on (their configs, features, seed, the fold's roles)."""
    blob = json.dumps({"p1": cfg["p1"], "p2": cfg["p2"], "features": cfg["features"], "seed": cfg["seed"],
                       "classes": cfg["labels"]["classes"], "folds": sorted(zip(fk["actor"].tolist(), fk["role"].tolist()))},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]
index = load_index(cfg)
feats = load_features(cfg, "cond")

# FIXED FOLDS, SHARED WITH THE DEEP MODEL
fold_file = path(cfg, "interim") / "outer_folds.csv"
if fold_file.exists():
    folds = pd.read_csv(fold_file)
    if folds["fold"].nunique() != args.folds:
        raise SystemExit(f"{fold_file} has {folds['fold'].nunique()} folds; delete it to use --folds {args.folds}")
else:
    folds = outer_folds(index, cfg, args.folds)
    folds.to_csv(fold_file, index=False)
print("actors per fold and role:\n", folds.groupby(["fold", "role"]).size().unstack(fill_value=0))

g = cfg["p3"]
RHOS = (0.0, float(g["rho"]), 1.0)
MAIN = ["product rule", "fixed-weight fusion", "P3 (rho=0)", "P3", "P3 (rho=1)"]


def single(dims, m):
    mdl = RobustFusion.product_rule(dims, K)
    mdl.theta = {k: (v if k == m else np.zeros_like(v)) for k, v in mdl.theta.items()}
    return mdl


# PER FOLD
for k in range(args.folds):
    fdir = out / f"fold_{k}"
    if (fdir / "preds.npz").exists() and not args.fresh:
        print(f"fold {k}: done, skipping")
        continue
    t0 = time.time()
    fdir.mkdir(parents=True, exist_ok=True)
    fk = folds[folds["fold"] == k]
    idx = index.copy()
    idx["split"] = idx["actor"].map(dict(zip(fk["actor"], fk["role"])))
    sp = {s: assemble(idx[idx["split"] == s].reset_index(drop=True), feats, cfg, "cond") for s in ("train", "cal", "test")}
    logits, betas, lambdas = {s: {} for s in ("cal", "test")}, {}, {}
    cache = path(cfg, "interim") / "p1_cache" / f"fold{k}_{p1_key(fk)}.npz"
    if cache.exists():  # P1 + P2 DO NOT DEPEND ON P3 SETTINGS: REUSE
        c = np.load(cache)
        if all(np.array_equal(c[f"ids_{s}"], sp[s].clip_ids.astype(str)) for s in ("cal", "test")):
            for m in MODALITIES:
                for s in ("cal", "test"):
                    logits[s][m] = c[f"z_{s}_{m}"]
                betas[m], lambdas[m] = float(c[f"beta_{m}"]), float(c[f"lambda_{m}"])
            print(f"fold {k}: P1/P2 loaded from cache")
    if not betas:
        for m in MODALITIES:
            clf, std, _ = fit_p1(sp["train"], cfg, m)
            lambdas[m] = clf.lam
            for s in ("cal", "test"):
                logits[s][m] = logits_for(sp[s], clf, std, m)
            betas[m] = fit_p2(logits["cal"][m], sp["cal"], m, cfg)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{f"ids_{s}": sp[s].clip_ids.astype(str) for s in ("cal", "test")},
                 **{f"z_{s}_{m}": logits[s][m] for s in ("cal", "test") for m in MODALITIES},
                 **{f"beta_{m}": betas[m] for m in MODALITIES}, **{f"lambda_{m}": lambdas[m] for m in MODALITIES})
    fd = {s: fusion_data(sp[s], logits[s], betas, cfg) for s in ("cal", "test")}
    dims = fd["cal"].dims()

    fcfg = {**cfg, "p3": {**cfg["p3"]}}
    gamma = fcfg["p3"]["gamma"]
    if g.get("gamma_select", {}).get("enabled"):
        gs = g["gamma_select"]
        gamma, _ = select_gamma(fd["cal"], sp["cal"].actors, P3Params.from_cfg(fcfg), gs["grid"], gs["folds"], gs["metric"])
        fcfg["p3"]["gamma"] = gamma

    methods = {
        "audio only": single(dims, "a"),
        "vision only": single(dims, "v"),
        "product rule": RobustFusion.product_rule(dims, K),
        "fixed-weight fusion": RobustFusion(P3Params.from_cfg(fcfg, rho=0.0, eta=0.0, alpha=None, use_quality=False, gamma=1e-3)),
        "P3 (rho=0)": RobustFusion(P3Params.from_cfg(fcfg, rho=RHOS[0])),
        "P3": RobustFusion(P3Params.from_cfg(fcfg, rho=RHOS[1])),
        "P3 (rho=1)": RobustFusion(P3Params.from_cfg(fcfg, rho=RHOS[2])),
    }
    for mdl in methods.values():
        if mdl.info.get("status") != "closed_form":
            mdl.fit(fd["cal"])
    te = fd["test"]
    np.savez(fdir / "preds.npz", clip_ids=sp["test"].clip_ids.astype(str), y=te.y, groups=sp["test"].eval_groups.astype(str),
             is_distress=te.is_distress, actors=sp["test"].actors, fold=np.full(te.N, k),
             **{f"P::{n}": m.predict_proba(te) for n, m in methods.items()},
             **{f"r::{n}": m.distress_logodds(te) for n, m in methods.items()},
             **{f"z::{m}": logits["test"][m] for m in MODALITIES},
             **{f"avail::{m}": sp["test"].mods[m].avail for m in MODALITIES},
             **{f"beta::{m}": np.full(te.N, betas[m]) for m in MODALITIES})
    save_json({"fold": k, "gamma": gamma, "betas": betas, "lambdas": lambdas,
               "theta": {n: m.state()["theta"] for n, m in methods.items()},
               "group_weights": methods["P3"].group_weights, "time_s": time.time() - t0}, fdir / "fold.json")
    print(f"fold {k}: {len(np.unique(sp['test'].actors))} test actors, gamma={gamma:g}, "
          f"P3 UAR={uar(te.y, methods['P3'].predict_proba(te).argmax(1), K):.4f} ({time.time() - t0:.0f}s)")

# POOLED OVER ALL ACTORS
Z = [np.load(out / f"fold_{k}" / "preds.npz") for k in range(args.folds)]
cat = lambda key: np.concatenate([z[key] for z in Z])  # noqa: E731
y, groups, dist, actors, fold = cat("y"), cat("groups"), cat("is_distress"), cat("actors"), cat("fold")
names = [n[3:] for n in Z[0].files if n.startswith("P::")]
P = {n: cat(f"P::{n}") for n in names}
R = {n: cat(f"r::{n}") for n in names}
np.savez(out / "pooled_preds.npz", clip_ids=cat("clip_ids"), y=y, groups=groups, is_distress=dist, actors=actors,
         fold=fold, **{f"P::{n}": P[n] for n in names}, **{f"r::{n}": R[n] for n in names})

res = {n: summarize(P[n], y, groups, K, nb, alarm=R[n] > 0, is_distress=dist, score=R[n]) for n in names}
for n in names:
    per_fold = [uar(y[fold == k], P[n][fold == k].argmax(1), K) for k in range(args.folds)]
    res[n]["uar_fold_mean"], res[n]["uar_fold_std"] = float(np.mean(per_fold)), float(np.std(per_fold))
    # ECE PER FOLD, THEN AVERAGED: POOLING FOLDS CAN CANCEL ERRORS
    res[n]["ece_fold_mean"] = fold_mean_ece(P[n], y, fold, nb)
    res[n]["nll_fold_mean"] = float(np.mean([nll(P[n][fold == k], y[fold == k]) for k in range(args.folds)]))
    # AUROC PER FOLD, THEN AVERAGED: THE POOLED AUROC MOVES WITH EACH FOLD'S OFFSET c0 AND TEMPERATURE
    res[n]["auroc_fold_mean"] = fold_mean_auroc(dist, R[n], fold)
cols = ["uar", "uar_fold_std", "worst_age_band_acc", "worst_condition_acc", "worst_group_acc", "ece_fold_mean",
        "nll_fold_mean", "far", "miss", "auroc_fold_mean"]
md = (f"## Outer {args.folds}-fold actor CV: pooled over {len(np.unique(actors))} actors, {len(y)} clips\n\n"
      + markdown_table([{"method": n, **{c: res[n][c] for c in cols}} for n in names], ["method", *cols]))
for nm in ("age_band", "condition"):
    keys = list(res["P3"][f"{nm}_acc"].keys())
    md += f"\n### Accuracy per {nm}\n\n" + markdown_table([{"method": n, **res[n][f"{nm}_acc"]} for n in names],
                                                          ["method", *keys])

# R2 PER FOLD
r2 = []
for m in MODALITIES:
    ok_all = cat(f"avail::{m}").astype(bool)
    z_all, b_all = cat(f"z::{m}"), cat(f"beta::{m}")
    per = {"ece_unc": [], "ece_T": [], "nll_unc": [], "nll_T": []}
    for k in range(args.folds):
        sel = ok_all & (fold == k)
        Pu, Pt = softmax(z_all[sel], 1), softmax(b_all[sel][:, None] * z_all[sel], 1)
        per["ece_unc"].append(ece(Pu, y[sel], nb))
        per["ece_T"].append(ece(Pt, y[sel], nb))
        per["nll_unc"].append(nll(Pu, y[sel]))
        per["nll_T"].append(nll(Pt, y[sel]))
    T = [1 / float(z["beta::" + m][0]) for z in Z]
    r2.append({"modality": m, "n": int(ok_all.sum()), "T per fold": ", ".join(f"{t:.2f}" for t in T),
               "ece uncal": f"{np.mean(per['ece_unc']):.4f} ± {np.std(per['ece_unc']):.4f}",
               "ece temp": f"{np.mean(per['ece_T']):.4f} ± {np.std(per['ece_T']):.4f}",
               "nll uncal": f"{np.mean(per['nll_unc']):.4f}", "nll temp": f"{np.mean(per['nll_T']):.4f}",
               "folds improved (ece)": f"{sum(a < b for a, b in zip(per['ece_T'], per['ece_unc']))}/{args.folds}"})
md += "\n### R2 per fold (single modality, available clips; mean ± sd over folds)\n\n" + markdown_table(
    r2, ["modality", "n", "T per fold", "ece uncal", "ece temp", "nll uncal", "nll temp", "folds improved (ece)"])

if args.boot:
    stats = ["uar", "worst_age_band_acc", "worst_condition_acc", "ece", "far", "miss"]
    f = lambda lo, hi: f"[{lo:.3f}, {hi:.3f}]"  # noqa: E731
    sig = lambda lo, hi: " *" if lo > 0 or hi < 0 else ""  # noqa: E731
    for ref in ("product rule", "P3 (rho=0)"):
        ci = bootstrap_methods({n: (P[n], R[n]) for n in MAIN}, y, groups, dist, actors,
                               reference=ref, B=args.boot, seed=cfg["seed"], folds=fold)
        if ref == "product rule":
            md += (f"\n## 95% CIs (actor bootstrap, {args.boot} resamples of {len(np.unique(actors))} actors)\n\n"
                   + markdown_table([{"method": n, **{s: f(*ci[f"{n}::{s}"]) for s in stats}} for n in MAIN],
                                    ["method", *stats])
                   + "\nECE: binned ECE is biased upward on small samples, and an actor resample keeps only ~63% "
                     "distinct clips per fold, so the resampled fold-mean ECEs, and with them this CI, can lie above "
                     "the ece_fold_mean point estimate. Compare methods with the paired differences below: both "
                     "sides of a difference carry about the same bias.\n")
        md += (f"\n### Paired differences vs {ref} (* = CI excludes 0)\n\n"
               + markdown_table([{"difference": f"{n} - {ref}", **{s: f(*ci[f"{n} - {ref}::{s}"]) + sig(*ci[f"{n} - {ref}::{s}"])
                                                                   for s in stats}} for n in MAIN if n != ref],
                                ["difference", *stats]))
        res[f"_bootstrap_vs_{ref}"] = {k_: list(v) for k_, v in ci.items()}

save_json(res, out / "pooled_results.json")
(out / "pooled.md").write_text(md)
print(md)
group_bars({n: res[n] for n in MAIN}, out / "pooled_age_band_acc.png", metric_key="age_band_acc",
           title="Accuracy per age band (pooled outer CV)")
group_bars({n: res[n] for n in MAIN}, out / "pooled_condition_acc.png", metric_key="condition_acc",
           title="Accuracy per condition (pooled outer CV)")
fpr, tpr, _ = roc_curve(dist, R["product rule"])
tradeoff({n: [(res[n]["far"], res[n]["miss"], None)] for n in ("P3 (rho=0)", "P3", "P3 (rho=1)")},
         out / "pooled_far_vs_miss.png", curves={"product rule, any threshold": (fpr, 1 - tpr)},
         title="Distress alarm (pooled outer CV)")
