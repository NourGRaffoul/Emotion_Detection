"""Metrics from Sec. 5: accuracy (UAR), robustness (worst-group accuracy), calibration (ECE),
and the distress alarm's false-alarm / miss rates."""
from __future__ import annotations

import numpy as np


def uar(y_true, y_pred, K: int | None = None) -> float:
    """Unweighted average recall = mean per-class recall over classes present in y_true."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(y_true) if K is None else [k for k in range(K) if np.any(y_true == k)]
    return float(np.mean([np.mean(y_pred[y_true == k] == k) for k in labels]))


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def nll(probs, y) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier(probs, y) -> float:
    Y = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - Y) ** 2, axis=1)))


def reliability_bins(probs, y, n_bins: int = 15):
    """Equal-width confidence bins (Guo et al.). Returns dict of arrays per bin."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    acc = np.bincount(idx, weights=correct, minlength=n_bins) / np.maximum(count, 1)
    mconf = np.bincount(idx, weights=conf, minlength=n_bins) / np.maximum(count, 1)
    return {"edges": edges, "count": count, "acc": acc, "conf": mconf}


def ece(probs, y, n_bins: int = 15) -> float:
    b = reliability_bins(probs, y, n_bins)
    return float(np.sum(b["count"] / b["count"].sum() * np.abs(b["acc"] - b["conf"])))


def group_accuracy(y_true, y_pred, groups) -> dict:
    return {str(g): float(np.mean(y_pred[groups == g] == y_true[groups == g])) for g in np.unique(groups)}


GROUP_PARTS = ("age_band", "condition")  # GROUPS ARE AGE BAND|CONDITION


def marginal_group_accuracy(y_true, y_pred, groups, names=GROUP_PARTS) -> dict:
    """Accuracy per value of each component of the group key, e.g. per age band and per
    condition. These groups are far larger than the |G| = 15 cells, so less noisy."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    parts = np.array([str(g).split("|") for g in groups])
    out = {}
    for j, nm in enumerate(names[: parts.shape[1]]):
        out[nm] = {str(v): float(np.mean(y_pred[parts[:, j] == v] == y_true[parts[:, j] == v]))
                   for v in np.unique(parts[:, j])}
    return out


def group_sizes(groups) -> dict:
    u, c = np.unique(np.asarray(groups).astype(str), return_counts=True)
    return {str(k): int(v) for k, v in zip(u, c)}


def distress_metrics(alarm, is_distress, score=None) -> dict:
    """False-alarm rate (type I, on non-distress), miss rate (type II, on distress), AUROC."""
    alarm, is_distress = np.asarray(alarm, bool), np.asarray(is_distress, bool)
    out = {
        "far": float(alarm[~is_distress].mean()) if (~is_distress).any() else float("nan"),
        "miss": float((~alarm[is_distress]).mean()) if is_distress.any() else float("nan"),
    }
    if score is not None and is_distress.any() and (~is_distress).any():
        from sklearn.metrics import roc_auc_score
        out["auroc"] = float(roc_auc_score(is_distress, score))
    return out


def summarize(probs, y, groups=None, K=None, n_bins=15, alarm=None, is_distress=None, score=None) -> dict:
    pred = probs.argmax(axis=1)
    out = {
        "n": int(len(y)),
        "uar": uar(y, pred, K or probs.shape[1]),
        "acc": accuracy(y, pred),
        "nll": nll(probs, y),
        "ece": ece(probs, y, n_bins),
        "brier": brier(probs, y),
    }
    if groups is not None:
        ga = group_accuracy(y, pred, groups)
        sizes = group_sizes(groups)
        out["worst_group_acc"] = min(ga.values())
        out["worst_group"] = min(ga, key=ga.get)
        out["worst_group_n"] = sizes[out["worst_group"]]
        out["group_acc"] = ga
        out["group_n"] = sizes
        if all("|" in str(g) for g in np.unique(groups)):
            for nm, acc in marginal_group_accuracy(y, pred, groups).items():
                out[f"worst_{nm}_acc"] = min(acc.values())
                out[f"worst_{nm}"] = min(acc, key=acc.get)
                out[f"{nm}_acc"] = acc
    if alarm is not None and is_distress is not None:
        out.update(distress_metrics(alarm, is_distress, score))
    return out


# OUTER CV: PER-FOLD STATISTICS, AVERAGED
def fold_mean_ece(probs, y, folds, n_bins: int = 15) -> float:
    """ECE per outer fold, then averaged: pooling folds can cancel opposite miscalibrations."""
    y, folds = np.asarray(y), np.asarray(folds)
    return float(np.mean([ece(probs[folds == k], y[folds == k], n_bins) for k in np.unique(folds)]))


def fold_mean_auroc(is_distress, score, folds) -> float:
    """AUROC per outer fold, then averaged. Unlike the AUROC of the pooled scores, it does not depend
    on per-fold offsets of the score (P3's c0, the NP threshold tau), which move the pooled ranking
    without changing any fold's own ranking. Folds with a single class are skipped."""
    from sklearn.metrics import roc_auc_score
    is_distress, score, folds = np.asarray(is_distress, bool), np.asarray(score), np.asarray(folds)
    vals = [roc_auc_score(is_distress[folds == k], score[folds == k]) for k in np.unique(folds)
            if 0 < is_distress[folds == k].sum() < (folds == k).sum()]
    return float(np.mean(vals)) if vals else float("nan")


# UNCERTAINTY
def cluster_bootstrap(stat_fn, clusters, B: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile CIs by resampling *clusters* (actors) with replacement: clips of one actor
    are not independent. `stat_fn(idx)` returns a dict of floats for the clip indices `idx`.
    Returns {key: (low, high)}."""
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in uniq}
    draws = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        draws.append(stat_fn(np.concatenate([members[c] for c in pick])))
    a = (1 - level) / 2 * 100
    return {k: (float(np.nanpercentile([d[k] for d in draws], a)),
                float(np.nanpercentile([d[k] for d in draws], 100 - a))) for k in draws[0]}


def _group_codes(groups, names=GROUP_PARTS) -> dict:
    """Integer codes per component of the group key, computed once (fast inside the bootstrap)."""
    parts = np.array([str(g).split("|") for g in groups])
    return {nm: np.unique(parts[:, j], return_inverse=True)[1] for j, nm in enumerate(names[: parts.shape[1]])}


def headline_stats(P, r, y, codes, is_distress, idx, K=None, folds=None) -> dict:
    """The comparison metrics on a subset of clips (used inside the bootstrap).
    `codes`: output of _group_codes for all clips. With `folds` (outer CV), ECE is the mean of the
    per-fold ECEs, matching the ece_fold_mean point estimates of the outer-CV tables."""
    y, is_distress = np.asarray(y)[idx], np.asarray(is_distress)[idx]
    pred = P[idx].argmax(1)
    correct = (pred == y).astype(float)
    e = ece(P[idx], y) if folds is None else fold_mean_ece(P[idx], y, np.asarray(folds)[idx])
    out = {"uar": uar(y, pred, K or P.shape[1]), "ece": e}
    for nm, c in codes.items():
        ci = c[idx]
        n = np.bincount(ci)
        acc = np.bincount(ci, weights=correct)[n > 0] / n[n > 0]
        out[f"worst_{nm}_acc"] = float(acc.min())
    if r is not None:
        alarm = r[idx] > 0
        out["far"] = float(alarm[~is_distress].mean()) if (~is_distress).any() else np.nan
        out["miss"] = float((~alarm[is_distress]).mean()) if is_distress.any() else np.nan
    return out


def bootstrap_methods(preds: dict, y, groups, is_distress, actors, reference: str | None = None,
                      B: int = 1000, seed: int = 0, folds=None) -> dict:
    """CIs for each method's headline stats, plus paired differences (method - reference)
    computed on the same resampled actors. preds: name -> (P, r). Pass `folds` for outer-CV
    predictions (ECE becomes the mean over folds)."""
    codes = _group_codes(groups)

    def stat(idx):
        out = {}
        per = {m: headline_stats(P, r, y, codes, is_distress, idx, folds=folds) for m, (P, r) in preds.items()}
        for m, d in per.items():
            for k, v in d.items():
                out[f"{m}::{k}"] = v
                if reference is not None and m != reference and k in per[reference]:
                    out[f"{m} - {reference}::{k}"] = v - per[reference][k]
        return out
    return cluster_bootstrap(stat, actors, B, seed)


def np_threshold(r_cal, is_distress_cal, alpha: float) -> float:
    """Smallest threshold tau such that the alarm r > tau satisfies P3's constraint (d) on the
    calibration clips: mean over non-distress clips of (1 + r_i - tau)_+ <= alpha. Applying the
    same constraint with the same alpha gives any scorer a like-for-like false-alarm budget."""
    neg = np.asarray(r_cal)[~np.asarray(is_distress_cal, bool)]
    if len(neg) == 0:
        return 0.0
    surrogate = lambda t: float(np.mean(np.maximum(0.0, 1.0 + neg - t)))  # noqa: E731
    lo, hi = float(neg.min()) - 2.0, float(neg.max()) + 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if surrogate(mid) > alpha else (lo, mid)
    return hi
