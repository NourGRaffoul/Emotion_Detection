r"""R3: group DRO for the convex classifier (Sagawa et al. 2020; Hu et al. 2018).

Group-robust P1 (epigraph form, same group-size adjustment as P3):

    min_{W,b,t} (1-rho) 1/N sum_i l_i + rho t + lambda ||W||_F^2
    s.t.        R_g(W,b) + C/sqrt(N_g) <= t      for all g

KKT => with dual variables mu_g >= 0, sum_g mu_g = rho, the DRO solution also minimises the
*importance-weighted* ERM objective with per-clip weights (1-rho)/N + mu_{g(i)}/N_g.
`importance_weights_from_duals` builds those weights; R3 checks numerically that refitting
plain P1 with them recovers W_DRO (true for convex losses, not for deep nets).
"""
from __future__ import annotations

import logging

import numpy as np

from .p1_classifier import fit_softmax

log = logging.getLogger(__name__)


def fit_group_dro_softmax(X, y, K, groups, lam, rho=1.0, C_adj=0.0, solver="CLARABEL"):
    import cvxpy as cp
    N, d = X.shape
    Y = np.eye(K)[y]
    W, b, t = cp.Variable((K, d)), cp.Variable(K), cp.Variable()
    Z = X @ W.T + np.ones((N, 1)) @ cp.reshape(b, (1, K), order="C")
    ell = cp.Variable(N)  # EPIGRAPH OF PER-CLIP LOSSES
    epi = cp.log_sum_exp(Z, axis=1) - cp.sum(cp.multiply(Y, Z), axis=1) <= ell
    gs = np.unique(groups)
    cons = {}
    for g in gs:
        idx = np.flatnonzero(groups == g)
        cons[g] = cp.sum(ell[idx]) / len(idx) + C_adj / np.sqrt(len(idx)) <= t
    obj = (1 - rho) * cp.sum(ell) / N + rho * t + lam * cp.sum_squares(W)
    prob = cp.Problem(cp.Minimize(obj), [epi, *cons.values(), b[K - 1] == 0])
    try:
        prob.solve(solver=solver)
    except cp.error.SolverError:
        log.warning("%s failed on group DRO; retrying with SCS", solver)
        prob.solve(solver="SCS", max_iters=20000)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"group DRO status {prob.status}")
    duals = {str(g): float(c.dual_value) for g, c in cons.items()}
    return W.value, b.value, duals


def importance_weights_from_duals(groups, duals: dict, rho: float) -> np.ndarray:
    groups = np.asarray(groups).astype(str)
    N = len(groups)
    sizes = {g: np.sum(groups == g) for g in np.unique(groups)}
    w = np.array([(1 - rho) / N + duals.get(g, 0.0) / sizes[g] for g in groups])
    return w / w.sum()


def group_balanced_weights(groups) -> np.ndarray:
    """Classical importance weighting: every group gets the same total weight."""
    groups = np.asarray(groups).astype(str)
    sizes = {g: np.sum(groups == g) for g in np.unique(groups)}
    w = np.array([1.0 / sizes[g] for g in groups])
    return w / w.sum()


def fit_importance_weighted(X, y, K, lam, weights, backend="cvxpy", solver="CLARABEL"):
    return fit_softmax(X, y, K, lam, backend=backend, sample_weight=weights, solver=solver)
