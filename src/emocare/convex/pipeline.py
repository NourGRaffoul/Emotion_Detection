"""Glue for the convex approach: P1 per modality -> logits -> P2 -> FusionData for P3."""
from __future__ import annotations

import logging

import numpy as np

from .. import MODALITIES
from ..labels import classes, distress_mask
from .data import SplitData
from .evidence import FusionData, build_fusion_data
from .p1_classifier import SoftmaxClassifier, Standardizer, select_lambda
from .p2_calibration import calibrated_log_posterior, fit_temperature

log = logging.getLogger(__name__)


def fit_p1(train: SplitData, cfg: dict, modality: str, lam: float | None = None):
    """Standardise on train, choose lambda by actor-grouped CV (unless given), fit P1."""
    c = cfg["p1"]
    K = len(classes(cfg))
    md = train.mods[modality]
    std = Standardizer().fit(md.X)
    ok = md.avail
    X, y, actors = std.transform(md.X)[ok], train.y[ok], train.actors[ok]
    cv_rows = None
    if lam is None:
        # CV WITH THE FAST BACKEND, FINAL FIT WITH THE CONFIGURED ONE
        cv_backend = "sklearn" if c["backend"] == "cvxpy" else c["backend"]
        lam, cv_rows = select_lambda(X, y, actors, K, c["lambdas"], c["cv_folds"], cv_backend,
                                     c["select_metric"], c["class_weight"], c["solver"], cfg["seed"])
    clf = SoftmaxClassifier(lam, c["backend"], c["class_weight"], c["solver"]).fit(X, y, K)
    log.info("P1[%s]: lambda=%.1e, n_train=%d, d=%d", modality, lam, len(y), X.shape[1])
    return clf, std, cv_rows


def logits_for(split: SplitData, clf, std, modality: str) -> np.ndarray:
    """Raw logits z_i^m (rows of missing clips are computed on zeros and later masked by a_i^m)."""
    return clf.logits(std.transform(split.mods[modality].X))


def fit_p2(Z_cal: np.ndarray, cal: SplitData, modality: str, cfg: dict) -> float:
    ok = cal.mods[modality].avail
    beta = fit_temperature(Z_cal[ok], cal.y[ok], cfg["p2"]["backend"], cfg["p2"]["solver"])
    log.info("P2[%s]: beta=%.4f (T=%.3f)", modality, beta, 1 / beta if beta > 0 else np.inf)
    return beta


def fusion_data(split: SplitData, logits: dict, betas: dict, cfg: dict) -> FusionData:
    u = {m: calibrated_log_posterior(logits[m], betas[m]) for m in MODALITIES}
    return build_fusion_data(
        u=u,
        Q={m: split.mods[m].Q for m in MODALITIES},
        avail={m: split.mods[m].avail for m in MODALITIES},
        y=split.y, groups=split.groups, distress_mask=distress_mask(cfg),
    )
