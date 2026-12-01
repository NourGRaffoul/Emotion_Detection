r"""Second convex learner for P1: soft-margin SVM through its dual QP, eq. (2)

    max_alpha  1^T alpha - 1/2 alpha^T diag(y) K diag(y) alpha
    s.t.       y^T alpha = 0,  0 <= alpha <= C 1

Multiclass via one-vs-rest; the K decision values play the role of logits z_i^m and are
then temperature-scaled by P2 exactly like the softmax logits.
For the linear kernel the quadratic term is written as ||X^T diag(y) alpha||^2, which avoids
forming the N x N Gram matrix.
"""
from __future__ import annotations

import numpy as np


def rbf_kernel(A, B, gamma):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


def fit_svm_dual(X, ypm, C=1.0, kernel="linear", gamma=None, solver="CLARABEL", tol=1e-6):
    """Binary SVM, ypm in {-1,+1}. Returns (alpha, b, kernel_fn)."""
    import cvxpy as cp
    N, d = X.shape
    gamma = gamma or 1.0 / d
    a = cp.Variable(N)
    if kernel == "linear":
        quad = cp.sum_squares(X.T @ cp.multiply(ypm, a))
        kfn = lambda A, B: A @ B.T  # noqa: E731
    elif kernel == "rbf":
        Kmat = rbf_kernel(X, X, gamma)
        Q = (ypm[:, None] * Kmat) * ypm[None, :]
        quad = cp.quad_form(a, cp.psd_wrap(Q))
        kfn = lambda A, B: rbf_kernel(A, B, gamma)  # noqa: E731
    else:
        raise ValueError(kernel)
    prob = cp.Problem(cp.Maximize(cp.sum(a) - 0.5 * quad), [ypm @ a == 0, a >= 0, a <= C])
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"SVM dual status {prob.status}")
    alpha = np.clip(a.value, 0.0, C)
    f = kfn(X, X) @ (alpha * ypm)
    free = (alpha > tol * C) & (alpha < C * (1 - tol))
    sv = free if free.any() else alpha > tol * C
    b = float(np.mean(ypm[sv] - f[sv]))
    return alpha, b, kfn


class OvRSVM:
    def __init__(self, C=1.0, kernel="linear", gamma=None, solver="CLARABEL"):
        self.C, self.kernel, self.gamma, self.solver = C, kernel, gamma, solver

    def fit(self, X, y, K):
        self.X, self.models = X, []
        for k in range(K):
            ypm = np.where(y == k, 1.0, -1.0)
            alpha, b, kfn = fit_svm_dual(X, ypm, self.C, self.kernel, self.gamma, self.solver)
            sv = alpha > 1e-8
            self.models.append((self.X[sv], (alpha * ypm)[sv], b, kfn))
        return self

    def logits(self, X):
        return np.stack([kfn(X, Xs) @ coef + b for Xs, coef, b, kfn in self.models], axis=1)

    def predict(self, X):
        return self.logits(X).argmax(axis=1)
