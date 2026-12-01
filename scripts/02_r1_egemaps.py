"""R1: eGeMAPS baseline (Eyben et al. 2016) on clean CREMA-D audio.

Protocol as in the paper: linear SVM (exact dual, eq. (2), via libsvm), speaker-independent
CV (actor-grouped folds), per-speaker standardisation, instance up-sampling of training folds,
UAR for the 6 categories and for binary arousal / valence (EMO-DB mapping of Eyben Table 1).
Reported: UAR per C, best C, and the mean over C >= 0.0025 (their Table 2 protocol).
Reference points: Eyben avg. binary UAR eGeMAPS 79.71 (A) / 66.44 (V) on *other* corpora;
CREMA-D humans, audio only: 40.9 % (Cao et al.).

    python scripts/02_r1_egemaps.py           # uses every set in features.audio_sets
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC

from _common import markdown_table, results_dir, setup

from emocare.config import path
from emocare.convex.p1_classifier import Standardizer, per_speaker_standardise
from emocare.data.index import load_index
from emocare.eval.metrics import uar
from emocare.io import load_table, save_json
from emocare.labels import binary_target, classes, encode


def upsample(idx, y, rng):
    counts = np.bincount(y[idx])
    target = counts.max()
    out = [idx]
    for k, c in enumerate(counts):
        if 0 < c < target:
            out.append(rng.choice(idx[y[idx] == k], size=target - c, replace=True))
    return np.concatenate(out)


args, cfg = setup(__doc__)
rc = cfg["r1"]
index = load_index(cfg)
y6 = encode(index["label"], classes(cfg))
tasks = {"categories": y6, "arousal": binary_target(y6, cfg, "arousal"), "valence": binary_target(y6, cfg, "valence")}
actors = index["actor"].to_numpy()
rng = np.random.default_rng(cfg["seed"])
out_dir = results_dir(cfg, "r1")
rows = []

for fset in cfg["features"]["audio_sets"]:
    F = load_table(path(cfg, "features") / f"audio_{fset}_clean").set_index("clip_id").reindex(index["clip_id"])
    X = F.to_numpy(np.float64)
    ok = ~np.isnan(X).any(axis=1)
    print(f"{fset}: {X.shape[1]} parameters, {ok.sum()} usable clips")
    # PER-SPEAKER STANDARDISATION IS UNSUPERVISED: DO IT ONCE
    Z_ps = per_speaker_standardise(X, actors) if rc["per_speaker_standardisation"] else None
    for task, y in tasks.items():
        for C in rc["svm_C"]:
            pred = np.full(len(y), -1)
            for tr, te in GroupKFold(rc["n_folds"]).split(X, y, actors):
                tr, te = tr[ok[tr]], te[ok[te]]
                Z = Z_ps if Z_ps is not None else Standardizer().fit(X[tr]).transform(X)
                tr_fit = upsample(tr, y, rng) if rc["upsample"] else tr
                clf = SVC(kernel="linear", C=C).fit(Z[tr_fit], y[tr_fit])
                pred[te] = clf.predict(Z[te])
            score = uar(y[ok], pred[ok])
            rows.append({"feature_set": fset, "task": task, "C": C, "uar": score})
            print(f"  {task:10s} C={C:<8g} UAR={100 * score:.2f}")

df = pd.DataFrame(rows)
df.to_csv(out_dir / "r1_uar_by_C.csv", index=False)
summary = []
for (fset, task), g in df.groupby(["feature_set", "task"]):
    best = g.loc[g["uar"].idxmax()]
    summary.append({"feature_set": fset, "task": task, "best_C": float(best["C"]), "best_uar": float(best["uar"]),
                    "mean_uar_C>=0.0025": float(g[g["C"] >= 0.0025]["uar"].mean())})
save_json(summary, out_dir / "r1_summary.json")
md = markdown_table(summary, ["feature_set", "task", "best_C", "best_uar", "mean_uar_C>=0.0025"])
(out_dir / "r1_summary.md").write_text(md)
print(md)
