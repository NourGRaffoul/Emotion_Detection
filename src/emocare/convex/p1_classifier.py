r"""P1: per-modality multinomial logistic regression, eq. (1) of the proposal

    min_{W,b}  sum_i w_i [ lse(W phi_i + b) - (W phi_i + b)_{y_i} ] + lambda ||W||_F^2

with w_i = 1/N (or class-balanced weights summing to 1). b_K = 0 is fixed for uniqueness
(the loss is invariant to adding a constant to b, which is unpenalised).

Three backends solve the *same* objective:
  cvxpy   - the convex program as written (exponential cones; CLARABEL/SCS/ECOS)
  sklearn - LogisticRegression(C = 1/(2 lambda)) with the same sample weights (fast, for CV)
  scipy   - L-BFGS on the smooth objective with analytic gradient (reference / tests)
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax

from ..eval.metrics import nll as nll_metric, uar

log = logging.getLogger(__name__)


# PREPROCESSING
class Standardizer:
    """z-scoring fitted on available rows of the training split only; missing rows -> 0."""

    def fit(self, X: np.ndarray) -> "Standardizer":
        ok = ~np.isnan(X).any(axis=1)
        self.mu = X[ok].mean(axis=0)
        sd = X[ok].std(axis=0)
        self.sd = np.where(sd > 1e-8, sd, 1.0)
        return self

    def transform(self, X: np.ndarray, clip: float = 10.0) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        Z = np.clip(Z, -clip, clip)
        Z[np.isnan(Z).any(axis=1)] = 0.0
        return Z


def per_speaker_standardise(X: np.ndarray, speakers: np.ndarray) -> np.ndarray:
    """Eyben et al.'s per-speaker standardisation (used for R1)."""
    Z = np.zeros_like(X)
    for s in np.unique(speakers):
        m = speakers == s
        mu, sd = np.nanmean(X[m], axis=0), np.nanstd(X[m], axis=0)
        Z[m] = (X[m] - mu) / np.where(sd > 1e-8, sd, 1.0)
    return np.nan_to_num(Z)


def sample_weights(y: np.ndarray, K: int, mode: str | None = "balanced") -> np.ndarray:
    if mode in (None, "none"):
        w = np.ones(len(y))
    else:
        counts = np.bincount(y, minlength=K).astype(float)
        w = 1.0 / counts[y]
    return w / w.sum()


# OBJECTIVE
def objective(W, b, X, y, lam, w) -> float:
    Z = X @ W.T + b
    return float(np.sum(w * (logsumexp(Z, axis=1) - Z[np.arange(len(y)), y])) + lam * np.sum(W ** 2))


def _fix_reference(W, b):
    return W, b - b[-1]  # B_K = 0 (SHIFT INVARIANCE)


# BACKENDS
def _fit_cvxpy(X, y, K, lam, w, solver="CLARABEL", verbose=False):
    import cvxpy as cp
    N, d = X.shape
    Y = np.eye(K)[y]
    W = cp.Variable((K, d))
    b = cp.Variable(K)
    Z = X @ W.T + np.ones((N, 1)) @ cp.reshape(b, (1, K), order="C")
    loss = cp.sum(cp.multiply(w, cp.log_sum_exp(Z, axis=1) - cp.sum(cp.multiply(Y, Z), axis=1)))
    prob = cp.Problem(cp.Minimize(loss + lam * cp.sum_squares(W)), [b[K - 1] == 0])
    prob.solve(solver=solver, verbose=verbose)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"P1 cvxpy status {prob.status}")
    return W.value, b.value


def _fit_sklearn(X, y, K, lam, w):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0 / (2.0 * lam), max_iter=10000, tol=1e-8)
    clf.fit(X, y, sample_weight=w)
    if list(clf.classes_) != list(range(K)):
        raise ValueError("every class must appear in the training data")
    return _fix_reference(clf.coef_.copy(), clf.intercept_.copy())


def _fit_scipy(X, y, K, lam, w):
    from scipy.optimize import minimize
    N, d = X.shape
    Y = np.eye(K)[y]

    def f(theta):
        W, b = theta[:K * d].reshape(K, d), theta[K * d:]
        Z = X @ W.T + b
        lse = logsumexp(Z, axis=1)
        val = np.sum(w * (lse - np.sum(Y * Z, axis=1))) + lam * np.sum(W ** 2)
        G = w[:, None] * (softmax(Z, axis=1) - Y)
        return val, np.concatenate([(G.T @ X + 2 * lam * W).ravel(), G.sum(axis=0)])

    res = minimize(f, np.zeros(K * (d + 1)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": 1e-10, "ftol": 1e-14})
    W, b = res.x[:K * d].reshape(K, d), res.x[K * d:]
    return _fix_reference(W, b)


def fit_softmax(X, y, K, lam, backend="cvxpy", sample_weight=None, solver="CLARABEL"):
    w = np.full(len(y), 1.0 / len(y)) if sample_weight is None else sample_weight / sample_weight.sum()
    if backend == "cvxpy":
        try:
            return _fit_cvxpy(X, y, K, lam, w, solver)
        except Exception as e:  # SOLVER FAILURE
            # SAME SMOOTH OBJECTIVE: L-BFGS IS AN EXACT SUBSTITUTE
            log.warning("cvxpy/%s failed on P1 (%s); using scipy L-BFGS on the same objective",
                        solver, str(e).splitlines()[0][:120])
            return _fit_scipy(X, y, K, lam, w)
    if backend == "sklearn":
        return _fit_sklearn(X, y, K, lam, w)
    if backend == "scipy":
        return _fit_scipy(X, y, K, lam, w)
    raise ValueError(backend)


# ESTIMATOR
class SoftmaxClassifier:
    def __init__(self, lam=1e-2, backend="cvxpy", class_weight="balanced", solver="CLARABEL"):
        self.lam, self.backend, self.class_weight, self.solver = lam, backend, class_weight, solver

    def fit(self, X, y, K):
        self.K = K
        w = sample_weights(y, K, self.class_weight)
        self.W, self.b = fit_softmax(X, y, K, self.lam, self.backend, w, self.solver)
        return self

    def logits(self, X):
        return X @ self.W.T + self.b

    def log_proba(self, X):
        return log_softmax(self.logits(X), axis=1)

    def predict_proba(self, X):
        return np.exp(self.log_proba(X))

    def predict(self, X):
        return self.logits(X).argmax(axis=1)

    def state(self) -> dict:
        return {"W": self.W, "b": self.b, "lam": self.lam}


def select_lambda(X, y, actors, K, lambdas, n_folds=5, backend="sklearn", metric="uar",
                  class_weight="balanced", solver="CLARABEL", seed=0):
    """Actor-grouped K-fold CV over lambda. Returns (best_lambda, list of per-lambda scores)."""
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=n_folds)
    rows = []
    for lam in lambdas:
        scores = []
        for tr, te in gkf.split(X, y, groups=actors):
            clf = SoftmaxClassifier(lam, backend, class_weight, solver).fit(X[tr], y[tr], K)
            if metric == "uar":
                scores.append(uar(y[te], clf.predict(X[te]), K))
            else:
                scores.append(-nll_metric(clf.predict_proba(X[te]), y[te]))
        rows.append({"lambda": lam, "score": float(np.mean(scores)), "std": float(np.std(scores))})
        log.info("lambda=%.1e  %s=%.4f", lam, metric, rows[-1]["score"])
    best = max(rows, key=lambda r: r["score"])["lambda"]
    return best, rows
