"""Deliverable 2: convex program(s) vs the deep model on the same test clips.

Table 1: every method's test metrics (accuracy = UAR; robustness = worst age band / worst
         condition / worst of the 15 cells; calibration = ECE; distress alarm FAR / miss).
Table 2: 95% CIs from an actor-level bootstrap, and paired differences vs P3 on the same
         resampled actors (* = CI excludes 0).

    python scripts/09_compare.py [--name p1] [--boot 1000]
"""
import numpy as np

from _common import markdown_table, results_dir, setup

from emocare.eval.metrics import bootstrap_methods
from emocare.io import load_json


def extra(p):
    p.add_argument("--name", default="p1")
    p.add_argument("--boot", type=int, default=1000)


args, cfg = setup(__doc__, extra)
p3_dir, dl_dir = results_dir(cfg, args.name, "p3"), results_dir(cfg, "dl")
conv = {k: v for k, v in load_json(p3_dir / "p3_results.json").items() if not k.startswith("_")}
dl = {k: v for k, v in load_json(dl_dir / "dl_results.json").items() if not k.startswith("_")} \
    if (dl_dir / "dl_results.json").exists() else {}
allres = {**conv, **dl}
cols = ["uar", "worst_age_band_acc", "worst_condition_acc", "worst_group_acc", "ece", "nll", "far", "miss", "auroc"]
md = "## Test metrics\n\n" + markdown_table([{"method": k, **{c: v.get(c) for c in cols}} for k, v in allres.items()],
                                           ["method", *cols])
for nm in ("condition", "age_band"):
    keys = list(conv["P3"][f"{nm}_acc"].keys())
    md += f"\n### Accuracy per {nm}\n\n" + markdown_table(
        [{"method": k, **v.get(f"{nm}_acc", {})} for k, v in allres.items()], ["method", *keys])

# PAIRED BOOTSTRAP VS P3
cv = np.load(p3_dir / "test_preds.npz")
ids = cv["clip_ids"]
preds = {k: (cv[f"P::{k}"], cv[f"r::{k}"]) for k in ("product rule", "P3")}
if (dl_dir / "test_preds.npz").exists():
    dz = np.load(dl_dir / "test_preds.npz")
    pos = {c: i for i, c in enumerate(dz["clip_ids"])}
    missing = [c for c in ids if c not in pos]
    if missing:
        raise RuntimeError(f"{len(missing)} test clips have no DL prediction; rerun 07/08 on the same splits")
    order = np.array([pos[c] for c in ids])
    preds["DL (NP threshold)"] = (dz["P"][order], dz["r"][order])
    preds["DL (r > 0)"] = (dz["P"][order], dz["r_raw"][order])
if args.boot:
    ci = bootstrap_methods(preds, cv["y"], cv["groups"], cv["is_distress"], cv["actors"],
                           reference="P3", B=args.boot, seed=cfg["seed"])
    stats = ["uar", "worst_age_band_acc", "worst_condition_acc", "ece", "far", "miss"]
    f = lambda lo, hi: f"[{lo:.3f}, {hi:.3f}]"  # noqa: E731
    sig = lambda lo, hi: " *" if lo > 0 or hi < 0 else ""  # noqa: E731
    md += (f"\n## 95% CIs (actor bootstrap, {args.boot} resamples of {len(np.unique(cv['actors']))} test actors)\n\n"
           + markdown_table([{"method": k, **{s: f(*ci[f"{k}::{s}"]) for s in stats}} for k in preds], ["method", *stats])
           + "\n### Paired differences vs P3 (* = CI excludes 0)\n\n"
           + markdown_table([{"difference": f"{k} - P3", **{s: f(*ci[f"{k} - P3::{s}"]) + sig(*ci[f"{k} - P3::{s}"])
                                                           for s in stats}} for k in preds if k != "P3"],
                            ["difference", *stats]))
out = results_dir(cfg, "comparison")
(out / "comparison.md").write_text(md)
print(md)
