"""Evaluate P4: temperature scaling (P2) on the cal logits, then test metrics.

Distress alarm from the calibrated posterior, r_i = log P(D) - log P(not D):
  DL (r > 0)            plain decision
  DL (NP threshold)     threshold tau chosen on cal so that the DL alarm satisfies exactly P3's
                        constraint (d): mean over non-distress cal clips of (1 + r_i - tau)_+ <= alpha.
                        Same constraint, same alpha => a like-for-like false-alarm budget. (Bounding the
                        0-1 rate at alpha instead would allow ~2x P3's false alarms, since the hinge
                        surrogate is conservative.)
"""
import numpy as np
from scipy.special import logsumexp, softmax

from _common import markdown_table, results_dir, setup

from emocare.convex.p2_calibration import fit_temperature
from emocare.eval.metrics import summarize
from emocare.io import save_json
from emocare.labels import classes, distress_mask

args, cfg = setup(__doc__)
K, D, nb = len(classes(cfg)), distress_mask(cfg), cfg["p2"]["ece_bins"]
d = results_dir(cfg, "dl")
cal, te = np.load(d / "logits_cal.npz"), np.load(d / "logits_test.npz")
beta = fit_temperature(cal["logits"], cal["y"], cfg["p2"]["backend"], cfg["p2"]["solver"])
print(f"DL temperature: beta={beta:.4f}  T={1 / beta:.3f}")


def logodds(z):
    u = beta * z
    return logsumexp(u[:, D], 1) - logsumexp(u[:, ~D], 1)


rc, rt = logodds(cal["logits"]), logodds(te["logits"])
neg = ~D[cal["y"]]
alpha = cfg["p3"]["alpha"] or 1.0


def surrogate(t):  # CONSTRAINT (D); NON-INCREASING IN T
    return float(np.mean(np.maximum(0.0, 1.0 + rc[neg] - t)))


lo, hi = float(rc.min()) - 2.0, float(rc.max()) + 2.0
for _ in range(100):  # SMALLEST TAU WITHIN BUDGET
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if surrogate(mid) > alpha else (lo, mid)
tau = hi
print(f"NP threshold: tau={tau:.3f}, cal surrogate={surrogate(tau):.4f} <= alpha={alpha}, "
      f"cal FAR={np.mean(rc[neg] > tau):.4f}")
dist = D[te["y"]]
res = {}
for name, P, thr in (("DL uncalibrated", softmax(te["logits"], 1), 0.0),
                     ("DL (r > 0)", softmax(beta * te["logits"], 1), 0.0),
                     ("DL (NP threshold)", softmax(beta * te["logits"], 1), tau)):
    res[name] = summarize(P, te["y"], te["groups"].astype(str), K, nb, alarm=rt > thr, is_distress=dist, score=rt)
res["_calibration"] = {"beta": beta, "tau": tau, "alpha": alpha}
save_json(res, d / "dl_results.json")
np.savez(d / "test_preds.npz", clip_ids=te["clip_ids"].astype(str), P=softmax(beta * te["logits"], 1),
         r=rt - tau, r_raw=rt, actors=te["actors"])  # R > 0 IS THE NP ALARM
cols = ["uar", "worst_age_band_acc", "worst_condition_acc", "worst_group_acc", "ece", "nll", "far", "miss", "auroc"]
rows = [{"method": k, **{m: v[m] for m in cols}} for k, v in res.items() if not k.startswith("_")]
md = markdown_table(rows, ["method", *cols])
(d / "dl_results.md").write_text(md)
print(md)
