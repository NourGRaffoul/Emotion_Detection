"""R4, reverse direction: train a convex model on ElderReact (real older adults, spontaneous) and test it
on CREMA-D (actors, acted), per age band. Does a model trained on elders do better on the OLDER actors?

Model (convex throughout, same features as the main run: eGeMAPS audio, blendshape video):
  * per modality m and emotion e: binary ridge-logistic regression (class-balanced; the binary case of P1),
    C chosen on ElderReact dev by log-loss;
  * P2: one temperature per (m, e) fitted on dev (convex in beta);
  * fusion: product rule in log-odds, z_e = sum over available m of beta_{m,e} z_{m,e}
    (balanced training -> prior odds 1, so no prior correction);
  * distress score: noisy-OR of anger, fear, sadness, 1 - prod(1 - p_e).
Standardisation: 'source' = ElderReact-train statistics; 'target' = each dataset z-scored with its own
statistics (unsupervised, uses no CREMA-D labels).

Evaluated on CREMA-D clean features, one-vs-rest AUC for the 5 shared emotions and distress
(anger/fear/sadness vs the rest, incl. neutral), per age band, 95% actor-bootstrap CIs.
Reference: the CREMA-D-trained product rule from the outer CV (results/outer_cv/pooled_preds.npz), on the
clips whose assigned condition is clean, compared on exactly those clips (paired).
Age gap = mean AUC(>=50) - mean AUC(<40); "gap difference" = ElderReact gap - CREMA-D gap.

    python scripts/19_elderreact_to_cremad.py [--boot 1000]
Writes results/r4/elderreact_to_cremad.{md,json}
"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from _common import MODALITIES, markdown_table, results_dir, setup

from emocare.convex.data import assemble, load_features
from emocare.convex.p1_classifier import Standardizer
from emocare.data.index import load_index
from emocare.eval.metrics import cluster_bootstrap
from emocare.io import save_json
from emocare.labels import classes

args, cfg = setup(__doc__, lambda p: p.add_argument("--boot", type=int, default=1000))
emos = cfg["elderreact"]["emotions"]
K = classes(cfg)
SHARED = [e for e in emos if e in K]
DIST = [e for e in cfg["labels"]["distress"] if e in SHARED]
BANDS = ["<40", "40-49", ">=50"]
GRID = [1e-3, 1e-2, 1e-1, 1.0]
out = results_dir(cfg, "r4")

# DATA
eidx = load_index(cfg, "elderreact")
efeat = load_features(cfg, "clean", prefix="elderreact_")
er = {s: assemble(eidx[eidx["split"] == s].reset_index(drop=True), efeat, cfg, "clean", label_col="__none__")
      for s in ("train", "cal", "test")}
Y = {s: er[s].meta[SHARED].to_numpy().astype(int) for s in er}
cd = assemble(load_index(cfg), load_features(cfg, "clean"), cfg, "clean")
band = cd.meta["age_band"].astype(str).to_numpy()
print(f"ElderReact train/dev/test: {er['train'].N}/{er['cal'].N}/{er['test'].N} clips; "
      f"CREMA-D: {cd.N} clips, {len(np.unique(cd.actors))} actors")


def wlogloss(y, z):
    """class-balanced log-loss of logits z (matches the balanced training objective)."""
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
    return float(np.mean(w * np.logaddexp(0, -(2 * y - 1) * z)))


def fit_model():
    """Returns predict(split_data, stats) -> (N, |SHARED|) fused probabilities, and dev-selection info."""
    std = {m: Standardizer().fit(er["train"].mods[m].X) for m in MODALITIES}
    clfs, info = {}, []
    for m in MODALITIES:
        tr, dv = er["train"].mods[m], er["cal"].mods[m]
        Xtr, Xdv = std[m].transform(tr.X)[tr.avail], std[m].transform(dv.X)[dv.avail]
        for j, e in enumerate(SHARED):
            ytr, ydv = Y["train"][tr.avail, j], Y["cal"][dv.avail, j]
            best = None
            for C in GRID:
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Xtr, ytr)
                loss = wlogloss(ydv, clf.decision_function(Xdv))
                if best is None or loss < best[0]:
                    best = (loss, C, clf)
            z = best[2].decision_function(Xdv)
            beta = minimize_scalar(lambda b: wlogloss(ydv, b * z), bounds=(1e-3, 10), method="bounded").x
            clfs[m, e] = (best[2], beta)
            info.append({"modality": m, "emotion": e, "C": best[1], "beta": float(beta),
                         "dev_auc": float(roc_auc_score(ydv, z))})

    def predict(sd, own_stats=False):
        Z = np.zeros((sd.N, len(SHARED)))
        for m in MODALITIES:
            md = sd.mods[m]
            s = Standardizer().fit(md.X) if own_stats else std[m]
            X = s.transform(md.X)
            for j, e in enumerate(SHARED):
                clf, beta = clfs[m, e]
                Z[:, j] += np.where(md.avail, beta * clf.decision_function(X), 0.0)
        return 1 / (1 + np.exp(-Z))

    return predict, info


predict, info = fit_model()
P_er_test = predict(er["test"])
sanity = {e: float(roc_auc_score(Y["test"][:, j], P_er_test[:, j])) for j, e in enumerate(SHARED)}
# IN-DOMAIN DISTRESS: ANY OF ANGER, FEAR, SADNESS PRESENT; NOISY-OR SCORE
dj = [SHARED.index(e) for e in DIST]
sanity["distress"] = float(roc_auc_score(Y["test"][:, dj].max(1), 1 - np.prod(1 - P_er_test[:, dj], axis=1)))
print("ElderReact test AUC (sanity, should be ~0.55-0.75):", {k: round(v, 3) for k, v in sanity.items()})

# SCORES ON CREMA-D
ER = {"ElderReact model (source stats)": predict(cd), "ElderReact model (target stats)": predict(cd, own_stats=True)}


def er_scores(P):
    S = {e: P[:, j] for j, e in enumerate(SHARED)}
    S["distress"] = 1 - np.prod([1 - P[:, SHARED.index(e)] for e in DIST], axis=0)
    return S


scores = {name: er_scores(P) for name, P in ER.items()}
labels = {e: (cd.y == K.index(e)).astype(int) for e in SHARED}
labels["distress"] = np.isin(cd.y, [K.index(e) for e in DIST]).astype(int)

# CREMA-D-TRAINED REFERENCE
ref = None
f = results_dir(cfg, "outer_cv") / "pooled_preds.npz"
if f.exists():
    z = np.load(f, allow_pickle=True)
    pos = {c: i for i, c in enumerate(z["clip_ids"].astype(str))}
    o = np.array([pos.get(c, -1) for c in cd.clip_ids.astype(str)])
    ok = o >= 0
    cond = np.full(cd.N, "", dtype=object)
    cond[ok] = [str(g).split("|")[1] for g in z["groups"][o[ok]]]
    clean_mask = cond == "clean"
    Pcd = np.full((cd.N, len(K)), np.nan)
    Pcd[ok] = z["P::product rule"][o[ok]]
    rcd = np.full(cd.N, np.nan)
    rcd[ok] = z["r::product rule"][o[ok]]
    ref = {e: Pcd[:, K.index(e)] for e in SHARED}
    ref["distress"] = rcd
    scores["CREMA-D model (outer CV, product rule)"] = ref
else:
    print(f"no {f}: skipping the CREMA-D reference")
    clean_mask = np.zeros(cd.N, bool)

KEYS = SHARED + ["distress"]


def aucs(S, idx):
    out = {}
    for e in KEYS:
        yy = labels[e][idx]
        out[e] = roc_auc_score(yy, S[e][idx]) if 0 < yy.sum() < len(yy) else np.nan
    out["mean"] = float(np.nanmean([out[e] for e in SHARED]))
    return out


def table(names, mask, title):
    rows = []
    for name in names:
        for b in ["all", *BANDS]:
            idx = np.flatnonzero(mask & ((band == b) if b != "all" else True))
            point = aucs(scores[name], idx)
            ci = cluster_bootstrap(lambda ii: {k: aucs(scores[name], idx[ii])[k] for k in ("mean", "distress")},
                                   cd.actors[idx], B=args.boot, seed=cfg["seed"]) if args.boot else {}
            fmt = lambda k: f"{point[k]:.3f}" + (f" [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if ci else "")  # noqa: E731
            rows.append({"model": name, "age band": b, "clips": len(idx), "actors": len(np.unique(cd.actors[idx])),
                         **{e: round(point[e], 3) for e in SHARED}, "mean AUC (5 emotions)": fmt("mean"),
                         "distress AUC": fmt("distress")})
    return f"### {title}\n\n" + markdown_table(rows, ["model", "age band", "clips", "actors", *SHARED,
                                                      "mean AUC (5 emotions)", "distress AUC"]), rows


md = "## R4 reverse: ElderReact-trained convex model tested on CREMA-D, per age band (AUC)\n\n"
md += "ElderReact test AUC of this model (sanity): " + ", ".join(f"{k} {v:.3f}" for k, v in sanity.items()) + "\n\n"
t1, rows1 = table(list(ER), np.ones(cd.N, bool), "All CREMA-D clips (clean features)")
md += t1
if ref is not None:
    t2, rows2 = table(list(scores), clean_mask & ~np.isnan(rcd),
                      "Clips whose assigned condition is clean (same clips for all models)")
    md += "\n" + t2

    # AGE GAP, PAIRED
    idx_all = np.flatnonzero(clean_mask & ~np.isnan(rcd))

    def gaps(ii):
        sub = idx_all[ii]
        o_ = {}
        for name in scores:
            hi = aucs(scores[name], sub[band[sub] == ">=50"])
            lo = aucs(scores[name], sub[band[sub] == "<40"])
            o_[f"{name}::mean"] = hi["mean"] - lo["mean"]
            o_[f"{name}::distress"] = hi["distress"] - lo["distress"]
        for k in ("mean", "distress"):
            for name in ER:
                o_[f"{name} vs CREMA-D::{k}"] = o_[f"{name}::{k}"] - o_[f"CREMA-D model (outer CV, product rule)::{k}"]
        return o_

    pt = gaps(np.arange(len(idx_all)))
    ci = cluster_bootstrap(gaps, cd.actors[idx_all], B=args.boot, seed=cfg["seed"]) if args.boot else {}
    grow = []
    for k in pt:
        name, metric = k.split("::")
        lo, hi = ci.get(k, (np.nan, np.nan))
        grow.append({"quantity": ("gap difference: " if " vs " in name else "age gap: ") + name, "metric": metric,
                     "value": f"{pt[k]:+.3f}", "95% CI": f"[{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else "")})
    md += ("\n### Age gap: AUC(>=50) - AUC(<40), and ElderReact gap - CREMA-D gap (clean-condition clips; "
           "* = CI excludes 0)\n\n" + markdown_table(grow, ["quantity", "metric", "value", "95% CI"]))
md += "\n### Dev selection (ElderReact)\n\n" + markdown_table(info, ["modality", "emotion", "C", "beta", "dev_auc"])
(out / "elderreact_to_cremad.md").write_text(md)
save_json({"sanity_test_auc": sanity, "dev": info, "all_clips": rows1}, out / "elderreact_to_cremad.json")
print(md)
print("written to", out / "elderreact_to_cremad.md")
