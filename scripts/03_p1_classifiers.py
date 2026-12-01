"""P1: per-modality convex classifiers on the train split; exports logits z^m for all splits.

    python scripts/03_p1_classifiers.py                  # softmax regression, eq. (1)
    python scripts/03_p1_classifiers.py --learner svm    # one-vs-rest SVM dual, eq. (2)
Outputs results/<p1|p1_svm>/: logits.npz, p1_{a,v}.json (parameters, lambda CV table), summary.
"""
import numpy as np

from _common import MODALITIES, results_dir, save_logits, setup

from emocare.convex.data import load_splits
from emocare.convex.p1_classifier import Standardizer
from emocare.convex.pipeline import fit_p1, logits_for
from emocare.convex.svm import OvRSVM
from emocare.eval.metrics import summarize
from emocare.io import save_json
from emocare.labels import classes


def extra(p):
    p.add_argument("--learner", choices=["softmax", "svm"], default="softmax")
    p.add_argument("--svm-C", type=float, default=0.01)


args, cfg = setup(__doc__, extra)
K = len(classes(cfg))
splits = load_splits(cfg, "cond")
if cfg["p1"]["train_variant"] == "clean":
    splits["train"] = load_splits(cfg, "clean", ("train",))["train"]
name = "p1" if args.learner == "softmax" else "p1_svm"
out = results_dir(cfg, name)

logits = {s: {} for s in splits}
summary = {}
for m in MODALITIES:
    if args.learner == "softmax":
        clf, std, cv_rows = fit_p1(splits["train"], cfg, m)
        save_json({"modality": m, **clf.state(), "mu": std.mu, "sd": std.sd, "cv": cv_rows}, out / f"p1_{m}.json")
    else:
        md = splits["train"].mods[m]
        std = Standardizer().fit(md.X)
        clf = OvRSVM(C=args.svm_C, solver=cfg["p1"]["solver"]).fit(std.transform(md.X)[md.avail],
                                                                   splits["train"].y[md.avail], K)
    for s, sd in splits.items():
        logits[s][m] = logits_for(sd, clf, std, m)
    te = splits["test"]
    ok = te.mods[m].avail
    z = logits["test"][m][ok]
    P = np.exp(z - z.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    summary[m] = summarize(P, te.y[ok], te.eval_groups[ok], K, cfg["p2"]["ece_bins"])
    print(f"[{m}] test (available clips, uncalibrated): UAR={summary[m]['uar']:.4f} "
          f"ECE={summary[m]['ece']:.4f} worst-group={summary[m]['worst_group_acc']:.4f} ({summary[m]['worst_group']})")

save_logits(cfg, splits, logits, name)
save_json(summary, out / "summary_test_uncalibrated.json")
