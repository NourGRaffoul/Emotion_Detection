r"""P2: temperature scaling (Guo et al. 2017), convex in beta = 1/T, eq. (3)

    min_{beta >= 0}  sum_{i in C} [ lse(beta z_i) - beta z_{i,y_i} ]

f(beta) is convex: lse composed with a linear map of the scalar beta.
f'(beta) = sum_i (E_{p_beta}[z_i] - z_{i,y_i}),  f''(beta) = sum_i Var_{p_beta}[z_i] >= 0.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax

BETA_MAX = 1e3


def nll_of_beta(beta: float, Z: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(logsumexp(beta * Z, axis=1) - beta * Z[np.arange(len(y)), y]))


def _fit_cvxpy(Z, y, solver="CLARABEL"):
    import cvxpy as cp
    beta = cp.Variable(nonneg=True)
    zy = Z[np.arange(len(y)), y].sum()
    prob = cp.Problem(cp.Minimize(cp.sum(cp.log_sum_exp(beta * Z, axis=1)) - beta * zy), [beta <= BETA_MAX])
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"P2 status {prob.status}")
    return float(beta.value)


def _fit_newton(Z, y, tol=1e-10, max_iter=100):
    """Safeguarded Newton on the 1-D convex problem (projected onto [0, BETA_MAX])."""
    zy = Z[np.arange(len(y)), y]
    beta = 1.0
    for _ in range(max_iter):
        P = softmax(beta * Z, axis=1)
        Ez = np.sum(P * Z, axis=1)
        g = np.sum(Ez - zy)
        h = np.sum(np.sum(P * Z ** 2, axis=1) - Ez ** 2)
        step = g / max(h, 1e-12)
        new = float(np.clip(beta - step, 0.0, BETA_MAX))
        # BACKTRACKING KEEPS IT MONOTONE
        f0 = nll_of_beta(beta, Z, y)
        while nll_of_beta(new, Z, y) > f0 + 1e-12 and abs(new - beta) > 1e-14:
            new = 0.5 * (new + beta)
        if abs(new - beta) < tol * max(1.0, beta):
            return new
        beta = new
    return beta


def fit_temperature(Z: np.ndarray, y: np.ndarray, backend: str = "cvxpy", solver: str = "CLARABEL") -> float:
    """Returns beta* (T* = 1/beta*). beta* = 0 means the logits carry no information."""
    if backend == "cvxpy":
        return _fit_cvxpy(Z, y, solver)
    if backend in ("scipy", "newton"):
        return _fit_newton(Z, y)
    raise ValueError(backend)


def calibrated_log_posterior(Z: np.ndarray, beta: float) -> np.ndarray:
    """u_i = log softmax(beta z_i)."""
    return log_softmax(beta * Z, axis=1)
