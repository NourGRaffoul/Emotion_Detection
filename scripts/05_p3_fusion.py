"""P3: robust convex fusion fitted on the cal split, evaluated on test, against baselines.

Methods (all on calibrated posteriors from P1+P2):
  audio only / vision only  single modality (uniform posterior when it is missing)
  product rule              w_m = 1 (theta°), no training
  fixed-weight fusion       learned constant weights, no quality, ERM (Bruemmer-style LR fusion)
  P3 (rho=0)                quality-aware weights + NP constraint, no group robustness
  P3                        full problem with the configured rho, eta, alpha, C_adj, gamma

gamma is chosen by actor-grouped CV on the cal split (p3.gamma_select). Robustness is reported
per age band and per condition (larger, less noisy groups than the 15 cells), with 95% CIs from
an actor-level bootstrap and paired differences against the product rule.

    python scripts/05_p3_fusion.py [--sweep] [--name p1] [--boot 1000]
"""
import numpy as np
from sklearn.metrics import roc_curve

from _common import MODALITIES, load_logits, markdown_table, results_dir, setup

from emocare.convex.data import QUALITY_COLS, load_splits
from emocare.convex.p3_fusion import P3Params, RobustFusion, select_gamma
from emocare.convex.pipeline import fusion_data
from emocare.eval.metrics import bootstrap_methods, summarize
from emocare.eval.plots import group_bars, tradeoff, weight_vs_quality
from emocare.io import load_json, save_json
from emocare.labels import classes


def extra(p):
    p.add_argument("--name", default="p1")
    p.add_argument("--sweep", action="store_true", help="also sweep rho, alpha and gamma (ablations)")
    p.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (0 disables)")


args, cfg = setup(__doc__, extra)
K = len(classes(cfg))
nb = cfg["p2"]["ece_bins"]
splits = load_splits(cfg, "cond", ("cal", "test"))
Z = load_logits(cfg, splits, args.name)
src = results_dir(cfg, args.name)
betas = {m: v["beta"] for m, v in load_json(src / "p2_betas.json").items()}
out = results_dir(cfg, args.name, "p3")
fd = {s: fusion_data(splits[s], Z[s], betas, cfg) for s in ("cal", "test")}
dims = fd["cal"].dims()
g = cfg["p3"]

# GAMMA BY CV ON CAL
gs = g.get("gamma_select", {})
gamma_cv = None
if gs.get("enabled"):
    best_gamma, gamma_cv = select_gamma(fd["cal"], splits["cal"].actors, P3Params.from_cfg(cfg),
                                        gs["grid"], gs["folds"], gs["metric"])
    print(markdown_table(gamma_cv, ["gamma", f"cv_{gs['metric']}", "std"]))
    print(f"selected gamma = {best_gamma:g} (by {gs['folds']}-fold actor-grouped CV on cal)\n")
    cfg["p3"]["gamma"] = best_gamma


EVAL_GROUPS = splits["test"].eval_groups  # AGE BAND X CONDITION


def evaluate(model, data):
    P = model.predict_proba(data)
    r = model.distress_logodds(data)
    return summarize(P, data.y, EVAL_GROUPS, K, nb, alarm=r > 0, is_distress=data.is_distress, score=r)


def single(m):
    mdl = RobustFusion.product_rule(dims, K)
    mdl.theta = {k: (v if k == m else np.zeros_like(v)) for k, v in mdl.theta.items()}
    return mdl


methods = {
    "audio only": single("a"),
    "vision only": single("v"),
    "product rule": RobustFusion.product_rule(dims, K),
    "fixed-weight fusion": RobustFusion(P3Params.from_cfg(cfg, rho=0.0, eta=0.0, alpha=None, use_quality=False, gamma=1e-3)),
    "P3 (rho=0)": RobustFusion(P3Params.from_cfg(cfg, rho=0.0)),
    "P3": RobustFusion(P3Params.from_cfg(cfg)),
}
results, rows = {}, []
for name, mdl in methods.items():
    if mdl.info.get("status") != "closed_form":
        mdl.fit(fd["cal"])
    res = evaluate(mdl, fd["test"])
    res["cal_terms"] = mdl.evaluate(fd["cal"])
    res["state"] = mdl.state()
    results[name] = res
    rows.append({"method": name, **{k: res[k] for k in ("uar", "worst_age_band_acc", "worst_condition_acc",
                                                         "worst_group_acc", "ece", "far", "miss", "auroc")}})

best = methods["P3"]
print("P3 theta:", {m: np.round(best.theta[m], 3).tolist() for m in MODALITIES}, " c0 =", round(best.c0, 3))
print("worst-case group mixture (dual of (a) / rho):",
      {k: round(v, 3) for k, v in sorted(best.group_weights.items(), key=lambda kv: -kv[1]) if v > 1e-3})
print("\ntest groups (n clips):", results["P3"]["group_n"])
md = markdown_table(rows, ["method", "uar", "worst_age_band_acc", "worst_condition_acc", "worst_group_acc",
                           "ece", "far", "miss", "auroc"])
print(md)
for nm in ("age_band", "condition"):
    print(f"\naccuracy per {nm}:")
    print(markdown_table([{"method": k, **v[f"{nm}_acc"]} for k, v in results.items()],
                         ["method", *results["P3"][f"{nm}_acc"].keys()]))

# ACTOR BOOTSTRAP CIS
if args.boot:
    te = fd["test"]
    preds = {k: (m.predict_proba(te), m.distress_logodds(te))
             for k, m in methods.items() if k in ("product rule", "fixed-weight fusion", "P3 (rho=0)", "P3")}
    ci = bootstrap_methods(preds, te.y, EVAL_GROUPS, te.is_distress, splits["test"].actors,
                           reference="product rule", B=args.boot, seed=cfg["seed"])
    results["_bootstrap_ci95"] = {k: list(v) for k, v in ci.items()}
    stats = ["uar", "worst_age_band_acc", "worst_condition_acc", "ece", "far", "miss"]
    fmt = lambda lo, hi: f"[{lo:.3f}, {hi:.3f}]"  # noqa: E731
    ci_rows = [{"method": k, **{s_: fmt(*ci[f"{k}::{s_}"]) for s_ in stats}} for k in preds]
    diff_rows = [{"difference": f"{k} - product rule",
                  **{s_: fmt(*ci[f"{k} - product rule::{s_}"]) + (" *" if ci[f"{k} - product rule::{s_}"][0] > 0
                                                                   or ci[f"{k} - product rule::{s_}"][1] < 0 else "")
                     for s_ in stats}} for k in preds if k != "product rule"]
    n_act = len(np.unique(splits["test"].actors))
    ci_md = (f"\n95% CIs, actor-level bootstrap ({args.boot} resamples of {n_act} test actors):\n"
             + markdown_table(ci_rows, ["method", *stats])
             + "\nPaired differences vs product rule (* = CI excludes 0):\n"
             + markdown_table(diff_rows, ["difference", *stats]))
    print(ci_md)
    md += ci_md

save_json({**results, "_gamma_cv": gamma_cv}, out / "p3_results.json")
te = fd["test"]
np.savez(out / "test_preds.npz", clip_ids=splits["test"].clip_ids.astype(str), y=te.y, groups=EVAL_GROUPS.astype(str),
         is_distress=te.is_distress, actors=splits["test"].actors,
         **{f"P::{k}": m.predict_proba(te) for k, m in methods.items()},
         **{f"r::{k}": m.distress_logodds(te) for k, m in methods.items()})
(out / "p3_results.md").write_text(md)
weight_vs_quality(best, {m: QUALITY_COLS[m] for m in MODALITIES}, out / "p3_weights_vs_quality.png")
group_bars({k: results[k] for k in ("product rule", "fixed-weight fusion", "P3 (rho=0)", "P3")}, out / "p3_group_acc.png")

if args.sweep:
    sweep = {"rho": [], "alpha": [], "gamma": []}
    for rho in g["sweep"]["rho"]:
        r = evaluate(RobustFusion(P3Params.from_cfg(cfg, rho=rho)).fit(fd["cal"]), fd["test"])
        sweep["rho"].append({"rho": rho, "uar": r["uar"], "worst_age_band_acc": r["worst_age_band_acc"],
                             "worst_condition_acc": r["worst_condition_acc"], "worst_group_acc": r["worst_group_acc"],
                             "ece": r["ece"]})
    for a in g["sweep"]["alpha"]:
        r = evaluate(RobustFusion(P3Params.from_cfg(cfg, alpha=a)).fit(fd["cal"]), fd["test"])
        sweep["alpha"].append({"alpha": a, "far": r["far"], "miss": r["miss"], "uar": r["uar"]})
    for gm in g["sweep"].get("gamma", []):
        mdl = RobustFusion(P3Params.from_cfg(cfg, gamma=gm)).fit(fd["cal"])
        r = evaluate(mdl, fd["test"])
        sweep["gamma"].append({"gamma": gm, "uar": r["uar"], "worst_age_band_acc": r["worst_age_band_acc"],
                               "worst_condition_acc": r["worst_condition_acc"], "ece": r["ece"],
                               "theta_a": str(np.round(mdl.theta["a"], 2).tolist()),
                               "theta_v": str(np.round(mdl.theta["v"], 2).tolist())})
    save_json(sweep, out / "p3_sweep.json")
    print(markdown_table(sweep["rho"], ["rho", "uar", "worst_age_band_acc", "worst_condition_acc", "worst_group_acc", "ece"]))
    print(markdown_table(sweep["alpha"], ["alpha", "far", "miss", "uar"]))
    print(markdown_table(sweep["gamma"], ["gamma", "uar", "worst_age_band_acc", "worst_condition_acc", "ece",
                                          "theta_a", "theta_v"]))

    # BASELINE ROC VS P3 ALPHA POINTS
    te = fd["test"]
    curves = {}
    for k in ("product rule", "fixed-weight fusion"):
        fpr, tpr, _ = roc_curve(te.is_distress, methods[k].distress_logodds(te))
        curves[f"{k}, any threshold"] = (fpr, 1 - tpr)
    tradeoff({"P3, alpha sweep": [(p["far"], p["miss"], p["alpha"]) for p in sweep["alpha"]]},
             out / "p3_far_vs_miss.png", curves=curves)
    tradeoff({"P3, rho sweep": [(p["uar"], p["worst_age_band_acc"], p["rho"]) for p in sweep["rho"]]},
             out / "p3_avg_vs_worst.png", xlabel="UAR", ylabel="worst age-band accuracy",
             title="Average vs worst age-band accuracy")
