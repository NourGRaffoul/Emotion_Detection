r"""Data side of P3 (Table 1): centered evidence e_i^m, distress log-odds delta_i^m, q-bar,
and the constant tensors that make the fused scores linear in the variables:

    s_i(theta, c) = sum_m sum_j theta_{m,j} (qbar_{i,j}^m e_i^m) + c          (4)
    r_i(theta, c0) = sum_m (theta_m^T qbar_i^m) delta_i^m + c0

B[m]     (N, K, d_m+1)  B[m][i,k,j] = qbar_{i,j}^m e_{i,k}^m
Delta[m] (N, d_m+1)     Delta[m][i,j] = qbar_{i,j}^m delta_i^m
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .. import MODALITIES


def centered_evidence(u: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """e_i = a_i (I - 11^T/K) u_i  (zero when the modality is missing)."""
    e = u - u.mean(axis=1, keepdims=True)
    return e * np.asarray(avail, float)[:, None]


def distress_logodds(u: np.ndarray, distress: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """delta_i = a_i [ log P(y in D) - log P(y not in D) ] from the calibrated posterior."""
    d = logsumexp(u[:, distress], axis=1) - logsumexp(u[:, ~distress], axis=1)
    return d * np.asarray(avail, float)


def qbar(Q: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((Q.shape[0], 1)), Q])


@dataclass
class FusionData:
    """Everything P3 needs for one split. All arrays are constants (data)."""
    B: dict  # M -> (N, K, D+1)
    Delta: dict  # M -> (N, D+1)
    Qbar: dict  # M -> (N, D+1)
    E: dict  # M -> (N, K)
    delta: dict  # M -> (N,)
    avail: dict  # M -> (N,) BOOL
    y: np.ndarray  # (N,)
    groups: np.ndarray  # (N,)
    is_distress: np.ndarray  # (N,) BOOL, Y IN D

    @property
    def N(self):
        return len(self.y)

    @property
    def K(self):
        return next(iter(self.E.values())).shape[1]

    def dims(self):
        return {m: self.Qbar[m].shape[1] for m in self.Qbar}

    def subset(self, idx) -> "FusionData":
        idx = np.asarray(idx)
        pick = lambda d: {m: v[idx] for m, v in d.items()}  # noqa: E731
        return FusionData(pick(self.B), pick(self.Delta), pick(self.Qbar), pick(self.E), pick(self.delta),
                          pick(self.avail), self.y[idx], self.groups[idx], self.is_distress[idx])


def build_fusion_data(u: dict, Q: dict, avail: dict, y, groups, distress_mask) -> FusionData:
    """u[m]: (N,K) calibrated log-posteriors; Q[m]: (N,d_m) quality; avail[m]: (N,) bool."""
    E, Dl, Qb, B, Delta = {}, {}, {}, {}, {}
    for m in MODALITIES:
        E[m] = centered_evidence(u[m], avail[m])
        Dl[m] = distress_logodds(u[m], distress_mask, avail[m])
        Qb[m] = qbar(Q[m])
        B[m] = E[m][:, :, None] * Qb[m][:, None, :]
        Delta[m] = Dl[m][:, None] * Qb[m]
    y = np.asarray(y)
    return FusionData(B, Delta, Qb, E, Dl, {m: np.asarray(avail[m], bool) for m in MODALITIES},
                      y, np.asarray(groups), distress_mask[y] if (y >= 0).all() else np.zeros(len(y), bool))
