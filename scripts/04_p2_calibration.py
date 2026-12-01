"""P2 / R2: temperature scaling (convex in beta = 1/T) fitted on the cal split; compared with
no calibration and matrix scaling (softmax regression on the logits, Guo et al.'s
higher-capacity alternative). Evaluated on the test split, available clips only.

    python scripts/04_p2_calibration.py [--name p1|p1_svm]
Outputs results/<name>/p2_betas.json, r2_calibration.{json,md}, reliability_{a,v}.png
"""
import numpy as np
from scipy.special import softmax

from _common import MODALITIES, load_logits, markdown_table, results_dir, setup

from emocare.convex.data import load_splits
from emocare.convex.p1_classifier import fit_softmax
from emocare.convex.pipeline import fit_p2
from emocare.eval.metrics import summarize
from emocare.eval.plots import reliability_diagram
from emocare.io import save_json
from emocare.labels import classes


def extra(p):
    p.add_argument("--name", default="p1", help="which P1 logits to calibrate (p1 | p1_svm)")


args, cfg = setup(__doc__, extra)
K = len(classes(cfg))
splits = load_splits(cfg, "cond", ("cal", "test"))
Z = load_logits(cfg, splits, args.name)
out = results_dir(cfg, args.name)
nb = cfg["p2"]["ece_bins"]
betas, rows = {}, []

for m in MODALITIES:
    cal, te = splits["cal"], splits["test"]
    okc, okt = cal.mods[m].avail, te.mods[m].avail
    zc, zt, yc, yt = Z["cal"][m][okc], Z["test"][m][okt], cal.y[okc], te.y[okt]
    betas[m] = fit_p2(Z["cal"][m], cal, m, cfg)
    Wm, bm = fit_softmax(zc, yc, K, lam=1e-4, backend="sklearn" if cfg["p1"]["backend"] == "cvxpy" else cfg["p1"]["backend"])
    probs = {
        "uncalibrated": softmax(zt, axis=1),
        f"temperature (T={1 / betas[m]:.2f})" if betas[m] > 0 else "temperature": softmax(betas[m] * zt, axis=1),
        "matrix scaling": softmax(zt @ Wm.T + bm, axis=1),
    }
    for method, P in probs.items():
        s = summarize(P, yt, te.eval_groups[okt], K, nb)
        rows.append({"modality": m, "method": method, "uar": s["uar"], "nll": s["nll"], "ece": s["ece"], "brier": s["brier"]})
    reliability_diagram({k: (v, yt) for k, v in probs.items()}, out / f"reliability_{m}.png", nb)

# PER-CONDITION CALIBRATION (TEST)
# GAP = CONFIDENCE - ACCURACY; > 0 MEANS OVERCONFIDENT
cond_rows = []
for m in MODALITIES:
    te = splits["test"]
    ok = te.mods[m].avail
    P = softmax(betas[m] * Z["test"][m][ok], axis=1)
    yt, cond = te.y[ok], te.meta["condition"].to_numpy()[ok]
    kinds = te.meta["v_kind"].fillna("").astype(str).to_numpy()[ok] if m == "v" else \
        te.meta["a_noise"].fillna("").astype(str).to_numpy()[ok]
    labels = np.where(kinds != "", np.char.add(np.char.add(cond.astype(str), ":"), kinds.astype(str)), cond.astype(str))
    for c in sorted(set(labels)):
        sel = labels == c
        conf, acc = float(P[sel].max(1).mean()), float((P[sel].argmax(1) == yt[sel]).mean())
        cond_rows.append({"modality": m, "condition": c, "n": int(sel.sum()), "acc": acc, "mean_conf": conf,
                          "gap": conf - acc, "ece": summarize(P[sel], yt[sel], None, K, nb)["ece"]})
save_json(cond_rows, out / "r2_per_condition.json")
cmd = markdown_table(cond_rows, ["modality", "condition", "n", "acc", "mean_conf", "gap", "ece"])
(out / "r2_per_condition.md").write_text(cmd)
print("\nPer-condition calibration on test (temperature-scaled; gap > 0 = overconfident):")
print(cmd)

save_json({m: {"beta": b, "T": (1 / b if b > 0 else None)} for m, b in betas.items()}, out / "p2_betas.json")
save_json(rows, out / "r2_calibration.json")
md = markdown_table(rows, ["modality", "method", "uar", "nll", "ece", "brier"])
(out / "r2_calibration.md").write_text(md)
print(md)
