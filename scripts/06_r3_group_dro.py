"""R3: group DRO vs ERM vs importance weighting for the convex classifier (Sagawa et al. 2020).

For each ridge weight lambda (Sagawa: strong regularisation is what makes group DRO help):
  ERM                     plain P1
  IW (group-balanced)     P1 with equal total weight per group
  group DRO               epigraph form, rho = 1 (C_adj = 0 and the configured C_adj)
  IW (DRO duals)          P1 refitted with the weights implied by the DRO duals
The last two should coincide (convex loss) - reported as the relative parameter gap.

    python scripts/06_r3_group_dro.py [--set r3.modality=v]
"""
import numpy as np

from _common import markdown_table, results_dir, setup

from emocare.convex.data import load_splits
from emocare.convex.group_dro import (fit_group_dro_softmax, fit_importance_weighted,
                                      group_balanced_weights, importance_weights_from_duals)
from emocare.convex.p1_classifier import Standardizer, fit_softmax
from emocare.eval.metrics import group_accuracy, uar
from emocare.io import save_json
from emocare.labels import classes

args, cfg = setup(__doc__)
K = len(classes(cfg))
m = cfg["r3"]["modality"]
solver, backend = cfg["p1"]["solver"], cfg["p1"]["backend"]
sp = load_splits(cfg, "cond", ("train", "test"))
tr, te = sp["train"], sp["test"]
std = Standardizer().fit(tr.mods[m].X)
oktr, okte = tr.mods[m].avail, te.mods[m].avail
X, y, g = std.transform(tr.mods[m].X)[oktr], tr.y[oktr], tr.groups[oktr]
Xt, yt, gt = std.transform(te.mods[m].X)[okte], te.y[okte], te.eval_groups[okte]
print(f"modality {m}: {len(y)} train clips in {len(np.unique(g))} groups")


def score(W, b):
    pred = (Xt @ W.T + b).argmax(1)
    ga = group_accuracy(yt, pred, gt)
    return {"uar": uar(yt, pred, K), "acc": float(np.mean(pred == yt)), "worst_group_acc": min(ga.values()),
            "worst_group": min(ga, key=ga.get)}


rows = []
for lam in cfg["r3"]["lambdas"]:
    fits = {
        "ERM": fit_softmax(X, y, K, lam, backend, None, solver),
        "IW (group-balanced)": fit_importance_weighted(X, y, K, lam, group_balanced_weights(g), backend, solver),
    }
    for C_adj in sorted({0.0, float(cfg["p3"]["C_adj"])}):
        W, b, duals = fit_group_dro_softmax(X, y, K, g, lam, rho=1.0, C_adj=C_adj, solver=solver)
        fits[f"group DRO (C={C_adj:g})"] = (W, b)
        Wi, bi = fit_importance_weighted(X, y, K, lam, importance_weights_from_duals(g, duals, 1.0), backend, solver)
        fits[f"IW from DRO duals (C={C_adj:g})"] = (Wi, bi)
        gap = np.linalg.norm(Wi - W) / max(np.linalg.norm(W), 1e-12)
        print(f"lambda={lam:.0e} C={C_adj:g}: ||W_IW - W_DRO|| / ||W_DRO|| = {gap:.2e}")
    for name, (W, b) in fits.items():
        rows.append({"lambda": lam, "method": name, **score(W, b)})

out = results_dir(cfg, "r3")
save_json(rows, out / f"r3_{m}.json")
md = markdown_table(rows, ["lambda", "method", "uar", "acc", "worst_group_acc", "worst_group"])
(out / f"r3_{m}.md").write_text(md)
print(md)
