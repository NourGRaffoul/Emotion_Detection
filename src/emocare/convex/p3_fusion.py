r"""P3: quality-aware, group-robust, Neyman-Pearson-constrained log-linear fusion, eq. (5)

 min_{theta,c,c0,t} (1-rho) 1/N sum_i L_i(theta,c) + rho t + eta/|P| sum_{i in P} (1 - r_i)_+
                    + gamma/2 ||theta - theta°||^2
 s.t. (a) R_g(theta,c) + C/sqrt(N_g) <= t                         for all g in G
      (b) theta_{m,0} + sum_j min(0, theta_{m,j}) >= 0             for all m
      (c) theta_{m,0} + sum_j max(0, theta_{m,j}) <= w_bar         for all m
      (d) 1/|N| sum_{i in N} (1 + r_i)_+ <= alpha,   c_K = 0

with s_i = sum_m (theta_m^T qbar_i^m) e_i^m + c,  L_i = lse(s_i) - s_{i,y_i},
R_g = mean_{i in I_g} L_i,  r_i = sum_m (theta_m^T qbar_i^m) delta_i^m + c0.

Switches (all keep the problem convex):
  rho = 0          -> no epigraph variable / group constraints (plain ERM fusion)
  eta = 0          -> no miss penalty
  alpha = None     -> no false-alarm constraint (d)
  use_quality=False-> slopes theta_{m,j>0} = 0: fixed-weight log-linear pooling (Bruemmer-style)
If both eta = 0 and alpha = None, c0 is fixed to 0 (it would otherwise be undetermined).
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.special import log_softmax, logsumexp

from .. import MODALITIES
from .evidence import FusionData

log = logging.getLogger(__name__)


@dataclass
class P3Params:
    rho: float = 0.5
    C_adj: float = 1.0
    eta: float = 1.0
    alpha: float | None = 0.25
    gamma: float = 1.0
    w_bar: float = 3.0
    use_quality: bool = True
    solver: str = "CLARABEL"
    verbose: bool = False

    @classmethod
    def from_cfg(cls, cfg: dict, **overrides) -> "P3Params":
        p = {k: v for k, v in cfg["p3"].items() if k in cls.__dataclass_fields__}
        p.update(overrides)
        return cls(**p)


def theta_ref(dims: dict) -> dict:
    """theta°: intercept 1, slopes 0 -> w_m(q) = 1 (product rule)."""
    return {m: np.r_[1.0, np.zeros(d - 1)] for m, d in dims.items()}


# NUMPY SIDE
def fused_scores(theta: dict, c: np.ndarray, data: FusionData) -> np.ndarray:
    return sum(np.einsum("nkj,j->nk", data.B[m], theta[m]) for m in MODALITIES) + c[None, :]


def fused_distress(theta: dict, c0: float, data: FusionData) -> np.ndarray:
    return sum(data.Delta[m] @ theta[m] for m in MODALITIES) + c0


def evaluate_objective(theta, c, c0, data: FusionData, p: P3Params) -> dict:
    """Evaluate every term and constraint of P3 at a point (used for reporting and tests)."""
    S = fused_scores(theta, c, data)
    L = logsumexp(S, axis=1) - S[np.arange(data.N), data.y]
    groups = np.unique(data.groups)
    R = {g: float(L[data.groups == g].mean()) for g in groups}
    adj = {g: R[g] + p.C_adj / np.sqrt(np.sum(data.groups == g)) for g in groups}
    t = max(adj.values())
    r = fused_distress(theta, c0, data)
    P, Nn = data.is_distress, ~data.is_distress
    miss = p.eta * np.mean(np.maximum(0, 1 - r[P])) if (p.eta and P.any()) else 0.0
    fa = float(np.mean(np.maximum(0, 1 + r[Nn]))) if Nn.any() else 0.0
    ref = theta_ref({m: len(v) for m, v in theta.items()})
    reg = p.gamma / 2 * sum(np.sum((theta[m] - ref[m]) ** 2) for m in theta)
    obj = (1 - p.rho) * L.mean() + (p.rho * t if p.rho > 0 else 0.0) + miss + reg
    w_lo = {m: theta[m][0] + np.minimum(0, theta[m][1:]).sum() for m in theta}
    w_hi = {m: theta[m][0] + np.maximum(0, theta[m][1:]).sum() for m in theta}
    return {
        "objective": float(obj), "avg_ce": float(L.mean()), "group_risk": R, "worst_adj_risk": float(t),
        "miss_term": float(miss), "fa_surrogate": fa, "reg": float(reg),
        "w_min": w_lo, "w_max": w_hi,
        "viol_b": float(max(0.0, -min(w_lo.values()))),
        "viol_c": float(max(0.0, max(w_hi.values()) - p.w_bar)),
        "viol_d": float(max(0.0, fa - p.alpha)) if p.alpha is not None else 0.0,
    }


# MODEL
class RobustFusion:
    def __init__(self, params: P3Params | None = None):
        self.p = params or P3Params()
        self.theta = self.c = self.c0 = self.t = None
        self.group_weights: dict = {}
        self.info: dict = {}

    # CONVEX PROGRAM
    def build(self, data: FusionData):
        import cvxpy as cp
        p, N, K = self.p, data.N, data.K
        th = {m: cp.Variable(data.Qbar[m].shape[1], name=f"theta_{m}") for m in MODALITIES}
        c = cp.Variable(K, name="c")
        c0 = cp.Variable(name="c0")

        # FUSED SCORES (4), LINEAR IN (THETA, C)
        cols = [cp.reshape(sum(data.B[m][:, k, :] @ th[m] for m in MODALITIES) + c[k], (N, 1), order="C")
                for k in range(K)]
        S = cp.hstack(cols)  # (N, K)
        Y = np.eye(K)[data.y]
        # ONE EPIGRAPH VARIABLE FOR THE PER-CLIP CE: NO LSE RE-CANONICALISATION PER GROUP
        ell = cp.Variable(N, name="ell")
        cons = [cp.log_sum_exp(S, axis=1) - cp.sum(cp.multiply(Y, S), axis=1) <= ell]
        r = sum(data.Delta[m] @ th[m] for m in MODALITIES) + c0  # DISTRESS LOG-ODDS

        ref = theta_ref(data.dims())
        obj = (1 - p.rho) * cp.sum(ell) / N + p.gamma / 2 * sum(cp.sum_squares(th[m] - ref[m]) for m in MODALITIES)
        group_cons, t = {}, None
        if p.rho > 0:  # (A)
            t = cp.Variable(name="t")
            obj = obj + p.rho * t
            for g in np.unique(data.groups):
                idx = np.flatnonzero(data.groups == g)
                group_cons[g] = cp.sum(ell[idx]) / len(idx) + p.C_adj / np.sqrt(len(idx)) <= t
            cons += list(group_cons.values())
        P_idx = np.flatnonzero(data.is_distress)
        N_idx = np.flatnonzero(~data.is_distress)
        if p.eta > 0 and len(P_idx):
            obj = obj + p.eta / len(P_idx) * cp.sum(cp.pos(1 - r[P_idx]))
        for m in MODALITIES:
            cons.append(th[m][0] - cp.sum(cp.neg(th[m][1:])) >= 0)  # (B)
            cons.append(th[m][0] + cp.sum(cp.pos(th[m][1:])) <= p.w_bar)  # (C)
            if not p.use_quality:
                cons.append(th[m][1:] == 0)
        if p.alpha is not None and len(N_idx):  # (D)
            cons.append(cp.sum(cp.pos(1 + r[N_idx])) / len(N_idx) <= p.alpha)
        if p.eta == 0 and p.alpha is None:
            cons.append(c0 == 0)
        cons.append(c[K - 1] == 0)
        prob = cp.Problem(cp.Minimize(obj), cons)
        return prob, dict(theta=th, c=c, c0=c0, t=t), group_cons

    def fit(self, data: FusionData) -> "RobustFusion":
        import cvxpy as cp
        prob, v, group_cons = self.build(data)
        assert prob.is_dcp(), "P3 is not DCP - check the construction"
        t0 = time.time()
        try:
            prob.solve(solver=self.p.solver, verbose=self.p.verbose)
        except cp.error.SolverError:
            log.warning("%s failed; retrying with SCS", self.p.solver)
            prob.solve(solver="SCS", verbose=self.p.verbose, max_iters=20000)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"P3 status {prob.status}")
        self.theta = {m: np.asarray(v["theta"][m].value).ravel() for m in MODALITIES}
        self.c = np.asarray(v["c"].value).ravel()
        self.c0 = float(v["c0"].value)
        self.t = float(v["t"].value) if v["t"] is not None else None
        # DUALS OF (A) / RHO = WORST-CASE GROUP MIXTURE
        if group_cons and self.p.rho > 0:
            self.group_weights = {str(g): float(con.dual_value) / self.p.rho for g, con in group_cons.items()}
        self.info = {"status": prob.status, "objective": float(prob.value), "solve_time_s": time.time() - t0,
                     "n_vars": int(sum(x.size for x in prob.variables())),
                     "n_constraints": len(prob.constraints)}
        log.info("P3 solved: %s", self.info)
        return self

    # PREDICTION
    def scores(self, data: FusionData) -> np.ndarray:
        return fused_scores(self.theta, self.c, data)

    def log_proba(self, data: FusionData) -> np.ndarray:
        return log_softmax(self.scores(data), axis=1)

    def predict_proba(self, data: FusionData) -> np.ndarray:
        return np.exp(self.log_proba(data))

    def distress_logodds(self, data: FusionData) -> np.ndarray:
        return fused_distress(self.theta, self.c0, data)

    def alarm(self, data: FusionData) -> np.ndarray:
        return self.distress_logodds(data) > 0

    def weight(self, m: str, Q: np.ndarray) -> np.ndarray:
        """Reliability weight w_m(q) = theta_m^T qbar for quality rows Q (n, d_m)."""
        return np.hstack([np.ones((len(Q), 1)), Q]) @ self.theta[m]

    def evaluate(self, data: FusionData) -> dict:
        return evaluate_objective(self.theta, self.c, self.c0, data, self.p)

    # SERIALISATION
    def state(self) -> dict:
        return {"params": asdict(self.p), "theta": {m: self.theta[m].tolist() for m in self.theta},
                "c": self.c.tolist(), "c0": self.c0, "t": self.t,
                "group_weights": self.group_weights, "info": self.info}

    @classmethod
    def from_state(cls, s: dict) -> "RobustFusion":
        obj = cls(P3Params(**s["params"]))
        obj.theta = {m: np.asarray(v) for m, v in s["theta"].items()}
        obj.c, obj.c0, obj.t = np.asarray(s["c"]), s["c0"], s["t"]
        obj.group_weights, obj.info = s.get("group_weights", {}), s.get("info", {})
        return obj

    @classmethod
    def product_rule(cls, dims: dict, K: int) -> "RobustFusion":
        """Baseline: w_m = 1, c = 0, c0 = 0 (alarm iff fused P(D) > P(not D))."""
        obj = cls(P3Params(rho=0, eta=0, alpha=None, use_quality=False))
        obj.theta, obj.c, obj.c0 = theta_ref(dims), np.zeros(K), 0.0
        obj.info = {"status": "closed_form"}
        return obj


def select_gamma(data: FusionData, actors, params: P3Params, grid, n_folds: int = 5, metric: str = "nll"):
    """Choose gamma by actor-grouped K-fold CV *within* the cal split (test is never touched).
    metric: 'nll' (held-out cross-entropy, rewards accuracy and calibration) or 'uar'.
    Returns (best_gamma, rows)."""
    from sklearn.model_selection import GroupKFold

    from ..eval.metrics import nll, uar
    actors = np.asarray(actors)
    k = min(n_folds, len(np.unique(actors)))
    folds = list(GroupKFold(n_splits=k).split(np.zeros(data.N), groups=actors))
    rows = []
    for gm in grid:
        scores = []
        for tr, te in folds:
            mdl = RobustFusion(replace(params, gamma=gm)).fit(data.subset(tr))
            P = mdl.predict_proba(data.subset(te))
            yt = data.y[te]
            scores.append(nll(P, yt) if metric == "nll" else -uar(yt, P.argmax(1), data.K))
        rows.append({"gamma": gm, f"cv_{metric}": float(np.mean(scores)), "std": float(np.std(scores))})
        log.info("gamma=%g  cv %s=%.4f", gm, metric, rows[-1][f"cv_{metric}"])
    best = min(rows, key=lambda r: r[f"cv_{metric}"])["gamma"]
    return best, rows
