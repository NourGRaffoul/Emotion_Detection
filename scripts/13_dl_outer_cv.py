"""P4 step 2: train the fusion head on the frozen embeddings, on exactly the same outer folds as
the convex pipeline (data/interim/outer_folds.csv): train on 'train' actors, early-stop on 'cal',
temperature-scale (P2) on 'cal', choose the alarm threshold on 'cal' with P3's constraint (d) at
the same alpha, predict the 'test' actors. Resumable per fold.

    python scripts/13_dl_outer_cv.py [--no-ram]
Outputs results/dl_outer/: fold_k/{preds.npz, fold.json}, pooled_preds.npz, pooled.md
"""
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from _common import markdown_table, results_dir, setup

from emocare.config import path
from emocare.convex.data import assemble, load_features
from emocare.convex.p2_calibration import fit_temperature
from emocare.data.index import load_index
from emocare.eval.metrics import fold_mean_auroc, fold_mean_ece, nll, np_threshold, summarize, uar
from emocare.io import save_json
from emocare.labels import classes, distress_mask

args, cfg = setup(__doc__, lambda p: p.add_argument("--no-ram", action="store_true",
                                                     help="read audio embeddings from disk (low-RAM machines)"))
import torch  # noqa: E402

from emocare.deep.emb_train import EmbArrays, predict, train_fold  # noqa: E402

K, D, nb = len(classes(cfg)), distress_mask(cfg), cfg["p2"]["ece_bins"]
alpha = cfg["p3"]["alpha"] if cfg["p3"]["alpha"] is not None else 1.0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = results_dir(cfg, "dl_outer")

full = assemble(load_index(cfg), load_features(cfg, "cond"), cfg, "cond")
emb = path(cfg, "emb")
ids = np.load(emb / "clip_ids.npy", allow_pickle=True).astype(str)  # OLDER RUNS SAVED OBJECTS
if not np.array_equal(ids, full.clip_ids.astype(str)):
    raise SystemExit("embeddings do not match the current clip list; rerun scripts/12_dl_embed.py")
A = np.load(emb / "audio.npy", mmap_mode="r")
if not args.no_ram:
    t0 = time.time()
    A = np.ascontiguousarray(A)  # ~3.7 GB IN RAM FOR FAST BATCHING
    print(f"audio embeddings loaded into RAM ({time.time() - t0:.0f}s)")
arr = EmbArrays(A, np.load(emb / "audio_len.npy"), np.load(emb / "video.npy"), np.load(emb / "video_mask.npy"),
                full.mods["a"].avail, full.mods["v"].avail, full.y)
folds = pd.read_csv(path(cfg, "interim") / "outer_folds.csv")
n_folds = folds["fold"].nunique()


def logodds(z, beta):
    u = beta * z
    return logsumexp(u[:, D], 1) - logsumexp(u[:, ~D], 1)


for k in range(n_folds):
    fdir = out / f"fold_{k}"
    if (fdir / "preds.npz").exists():
        print(f"fold {k}: done, skipping")
        continue
    t0 = time.time()
    fdir.mkdir(parents=True, exist_ok=True)
    fk = folds[folds["fold"] == k]
    role_of = dict(zip(fk["actor"], fk["role"]))
    role = np.array([role_of[a] for a in full.actors])
    tr, cal, te = (np.flatnonzero(role == r) for r in ("train", "cal", "test"))
    model, hist = train_fold(arr, tr, cal, cfg, K, device, seed=cfg["seed"] + k)
    zc, zt = predict(model, arr, cal, device), predict(model, arr, te, device)
    beta = fit_temperature(zc, full.y[cal], backend="newton")  # P2
    rc, rt = logodds(zc, beta), logodds(zt, beta)
    tau = np_threshold(rc, D[full.y[cal]], alpha)  # CONSTRAINT (D), SAME ALPHA
    Pt = softmax(beta * zt, 1)
    np.savez(fdir / "preds.npz", clip_ids=full.clip_ids[te].astype(str), y=full.y[te],
             groups=full.eval_groups[te].astype(str), is_distress=D[full.y[te]], actors=full.actors[te],
             fold=np.full(len(te), k), z=zt,
             **{"P::DL": Pt, "r::DL": rt - tau, "P::DL (r > 0)": Pt, "r::DL (r > 0)": rt,
                "P::DL uncalibrated": softmax(zt, 1), "r::DL uncalibrated": logodds(zt, 1.0)})
    layer_w = torch.softmax(model.layer_w.detach().cpu(), 0).numpy()
    save_json({"fold": k, "beta": beta, "T": 1 / beta if beta > 0 else None, "tau": tau, "history": hist,
               "wavlm_layer_weights": layer_w, "n_train": len(tr), "n_cal": len(cal), "n_test": len(te),
               "time_s": time.time() - t0}, fdir / "fold.json")
    print(f"fold {k}: {len(hist)} epochs, test UAR={uar(full.y[te], zt.argmax(1), K):.4f}, T={1 / beta:.2f}, "
          f"tau={tau:.2f} ({time.time() - t0:.0f}s)")

# POOLED
Z = [np.load(out / f"fold_{k}" / "preds.npz") for k in range(n_folds)]
cat = lambda key: np.concatenate([z[key] for z in Z])  # noqa: E731
y, groups, dist, actors, fold = cat("y"), cat("groups"), cat("is_distress"), cat("actors"), cat("fold")
names = [n[3:] for n in Z[0].files if n.startswith("P::")]
P, R = {n: cat(f"P::{n}") for n in names}, {n: cat(f"r::{n}") for n in names}
np.savez(out / "pooled_preds.npz", clip_ids=cat("clip_ids"), y=y, groups=groups, is_distress=dist, actors=actors,
         fold=fold, **{f"P::{n}": P[n] for n in names}, **{f"r::{n}": R[n] for n in names})
res = {}
for n in names:
    res[n] = summarize(P[n], y, groups, K, nb, alarm=R[n] > 0, is_distress=dist, score=R[n])
    res[n]["uar_fold_std"] = float(np.std([uar(y[fold == k], P[n][fold == k].argmax(1), K) for k in range(n_folds)]))
    res[n]["ece_fold_mean"] = fold_mean_ece(P[n], y, fold, nb)
    res[n]["nll_fold_mean"] = float(np.mean([nll(P[n][fold == k], y[fold == k]) for k in range(n_folds)]))
    # PER-FOLD AUROC, AVERAGED: "DL" (r - tau) AND "DL (r > 0)" (r) RANK EACH FOLD IDENTICALLY
    res[n]["auroc_fold_mean"] = fold_mean_auroc(dist, R[n], fold)
cols = ["uar", "uar_fold_std", "worst_age_band_acc", "worst_condition_acc", "ece_fold_mean", "nll_fold_mean",
        "far", "miss", "auroc_fold_mean"]
md = (f"## P4 (frozen encoders + cross-modal fusion head), outer {n_folds}-fold actor CV, "
      f"{len(np.unique(actors))} actors, {len(y)} clips\n\n"
      + markdown_table([{"method": n, **{c: res[n][c] for c in cols}} for n in names], ["method", *cols]))
for nm in ("age_band", "condition"):
    md += f"\n### Accuracy per {nm}\n\n" + markdown_table([{"method": n, **res[n][f"{nm}_acc"]} for n in names],
                                                          ["method", *res[names[0]][f"{nm}_acc"].keys()])
save_json(res, out / "pooled_results.json")
(out / "pooled.md").write_text(md)
print(md)
