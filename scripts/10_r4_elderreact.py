"""R4: ElderReact (Ma et al. 2019).

(a) Baselines in the spirit of the paper: one binary classifier per emotion (multi-label), trained
    on ElderReact train, C / depth picked on dev, scored on test (F1 and AUC). Our features replace
    theirs: eGeMAPS for COVAREP, MediaPipe blendshapes for OpenFace AUs.
(b) External older-adult test of the CREMA-D convex pipeline (P1+P2+P3 as fitted by scripts 03-05):
    per-emotion AUC of the fused posterior for the emotions shared with K, and distress AUC
    (target: anger, fear or sadness present; score: fused log-odds r).

    python scripts/01_extract_features.py --dataset elderreact   # first
    python scripts/10_r4_elderreact.py
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import SVC

from _common import MODALITIES, markdown_table, results_dir, setup

from emocare.convex.data import assemble, load_features
from emocare.convex.p1_classifier import Standardizer
from emocare.convex.p2_calibration import calibrated_log_posterior
from emocare.convex.p3_fusion import RobustFusion
from emocare.convex.evidence import build_fusion_data
from emocare.data.index import load_index
from emocare.io import load_json, save_json
from emocare.labels import classes, distress_mask

args, cfg = setup(__doc__, lambda p: p.add_argument("--name", default="p1"))
emos = cfg["elderreact"]["emotions"]
idx = load_index(cfg, "elderreact")
feats = load_features(cfg, "clean", prefix="elderreact_")
sp = {s: assemble(idx[idx["split"] == s].reset_index(drop=True), feats, cfg, "clean", label_col="__none__")
      for s in ("train", "cal", "test")}
out = results_dir(cfg, "r4")


def labels(s):
    return sp[s].meta[emos].to_numpy().astype(int)


def views(s):
    a, v = sp[s].mods["a"], sp[s].mods["v"]
    return {"audio": a.X, "video": v.X, "audio+video": np.hstack([a.X, v.X])}


def zscore_impute(Xtr, *others, clip=10.0):
    """z-score every column with train statistics of its *available* values, then a missing value -> 0
    (= the train mean). Per column, so in the audio+video view a clip without video keeps its audio."""
    mu, sd = np.nanmean(Xtr, axis=0), np.nanstd(Xtr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return [np.nan_to_num(np.clip((X - mu) / sd, -clip, clip)) for X in (Xtr, *others)]


# (A) WITHIN-DATASET BASELINES
rows = []
Ytr, Ycal, Yte = labels("train"), labels("cal"), labels("test")
Vtr, Vcal, Vte = views("train"), views("cal"), views("test")
for view in Vtr:
    Xtr, Xcal, Xte = zscore_impute(Vtr[view], Vcal[view], Vte[view])
    for model in ("svm", "gbt"):
        for j, e in enumerate(emos):
            if len(np.unique(Ytr[:, j])) < 2:
                continue
            grid = [1e-3, 1e-2, 1e-1, 1.0] if model == "svm" else [2, 3, 5]
            best, best_f1 = None, -1
            for h in grid:
                clf = (SVC(kernel="linear", C=h, class_weight="balanced", probability=False) if model == "svm"
                       else HistGradientBoostingClassifier(max_depth=h, class_weight="balanced", random_state=0))
                clf.fit(Xtr, Ytr[:, j])
                f1 = f1_score(Ycal[:, j], clf.predict(Xcal), zero_division=0)
                if f1 > best_f1:
                    best, best_f1 = clf, f1
            s = best.decision_function(Xte) if model == "svm" else best.predict_proba(Xte)[:, 1]
            auc = roc_auc_score(Yte[:, j], s) if len(np.unique(Yte[:, j])) == 2 else float("nan")
            rows.append({"view": view, "model": model, "emotion": e,
                         "f1": f1_score(Yte[:, j], best.predict(Xte), zero_division=0), "auc": auc})
save_json(rows, out / "r4_baselines.json")
summary = []
for (view, model), _ in sorted({(r["view"], r["model"]): 0 for r in rows}.items()):
    rr = [r for r in rows if r["view"] == view and r["model"] == model]
    summary.append({"view": view, "model": model, "mean_f1": float(np.mean([r["f1"] for r in rr])),
                    "mean_auc": float(np.nanmean([r["auc"] for r in rr]))})
md = "## (a) ElderReact baselines (test)\n\n" + markdown_table(summary, ["view", "model", "mean_f1", "mean_auc"])
md += "\n" + markdown_table(rows, ["view", "model", "emotion", "f1", "auc"])

# (B) EXTERNAL TEST OF THE CONVEX PIPELINE
src = results_dir(cfg, args.name)
p3_path = src / "p3" / "p3_results.json"
if p3_path.exists():
    te = sp["test"]
    betas = {m: v["beta"] for m, v in load_json(src / "p2_betas.json").items()}
    u = {}
    for m in MODALITIES:
        s = load_json(src / f"p1_{m}.json")
        std = Standardizer()
        std.mu, std.sd = np.asarray(s["mu"]), np.asarray(s["sd"])
        z = std.transform(te.mods[m].X) @ np.asarray(s["W"]).T + np.asarray(s["b"])
        u[m] = calibrated_log_posterior(z, betas[m])
    fd = build_fusion_data(u, {m: te.mods[m].Q for m in MODALITIES}, {m: te.mods[m].avail for m in MODALITIES},
                           np.full(te.N, -1), te.groups, distress_mask(cfg))
    ext = []
    p3res = load_json(p3_path)
    for name in ("product rule", "P3"):
        mdl = RobustFusion.from_state(p3res[name]["state"])
        P = mdl.predict_proba(fd)
        r = mdl.distress_logodds(fd)
        row = {"method": name}
        for j, e in enumerate(emos):
            if e in classes(cfg) and len(np.unique(Yte[:, j])) == 2:
                row[e] = roc_auc_score(Yte[:, j], P[:, classes(cfg).index(e)])
        dj = [emos.index(e) for e in cfg["labels"]["distress"] if e in emos]
        target = Yte[:, dj].max(axis=1)
        row["distress_auc"] = roc_auc_score(target, r) if len(np.unique(target)) == 2 else float("nan")
        row["alarm_rate"] = float(np.mean(r > 0))
        ext.append(row)
    save_json(ext, out / "r4_external.json")
    cols = ["method", *[e for e in emos if e in classes(cfg)], "distress_auc", "alarm_rate"]
    md += "\n## (b) CREMA-D-trained convex pipeline on ElderReact test (AUC)\n\n" + markdown_table(ext, cols)
    md += ("\nRead (b) against (a): ElderReact is hard even in-domain (mean AUC of the within-dataset baselines "
           "above), and it is multi-label, while CREMA-D has one acted label per clip plus neutral, so the "
           "distress target differs between the two datasets.\n")
else:
    md += "\n(b) skipped: run scripts 03-05 first.\n"
(out / "r4.md").write_text(md)
print(md)
