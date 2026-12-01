import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from conftest import HAS_CVXPY, needs_cvxpy, toy_classification, toy_fusion
from emocare.convex.evidence import centered_evidence, distress_logodds
from emocare.convex.p1_classifier import fit_softmax, objective
from emocare.convex.p2_calibration import fit_temperature, nll_of_beta
from emocare.convex.p3_fusion import P3Params, RobustFusion, evaluate_objective, theta_ref


# P1
@pytest.mark.parametrize("lam", [1e-3, 1e-1])
def test_p1_backends_solve_same_objective(lam):
    X, y = toy_classification()
    K = 3
    w = np.full(len(y), 1 / len(y))
    sols = {b: fit_softmax(X, y, K, lam, backend=b) for b in (["scipy", "sklearn"] + (["cvxpy"] if HAS_CVXPY else []))}
    vals = {b: objective(W, bb, X, y, lam, w) for b, (W, bb) in sols.items()}
    ref = vals["scipy"]
    for b, v in vals.items():
        assert v == pytest.approx(ref, rel=1e-5, abs=1e-7), (b, vals)
    for b, (W, bb) in sols.items():  # UNIQUE MINIMISER
        np.testing.assert_allclose(W, sols["scipy"][0], atol=1e-3)
        assert bb[-1] == pytest.approx(0.0, abs=1e-6)


# P2
def test_p2_newton_finds_minimum():
    rng = np.random.default_rng(1)
    Z = rng.normal(0, 3, (500, 4))
    y = np.array([rng.choice(4, p=softmax(0.3 * z)) for z in Z])  # TRUE BETA = 0.3
    beta = fit_temperature(Z, y, "newton")
    grid = np.linspace(0.01, 2, 400)
    assert nll_of_beta(beta, Z, y) <= min(nll_of_beta(b, Z, y) for b in grid) + 1e-6
    assert 0.2 < beta < 0.4
    if HAS_CVXPY:
        assert fit_temperature(Z, y, "cvxpy") == pytest.approx(beta, rel=1e-3)


def test_p2_uninformative_logits_give_beta_zero():
    rng = np.random.default_rng(2)
    Z = rng.normal(0, 1, (400, 3))
    y = rng.integers(0, 3, 400)
    Z[np.arange(400), (y + 1) % 3] += 3.0  # ANTI-INFORMATIVE: BEST BETA IS 0
    assert fit_temperature(Z, y, "newton") == pytest.approx(0.0, abs=1e-6)


# EVIDENCE
def test_centered_evidence_and_product_rule():
    rng = np.random.default_rng(3)
    ua, uv = (log_softmax(rng.normal(0, 2, (10, 5)), 1) for _ in range(2))
    ea = centered_evidence(ua, np.ones(10, bool))
    np.testing.assert_allclose(ea.sum(1), 0, atol=1e-12)
    assert np.all(centered_evidence(ua, np.zeros(10, bool)) == 0)
    # PRODUCT RULE: SOFTMAX(E_A + E_V) = NORMALISED P_A * P_V
    ev = centered_evidence(uv, np.ones(10, bool))
    prod = np.exp(ua + uv)
    np.testing.assert_allclose(softmax(ea + ev, 1), prod / prod.sum(1, keepdims=True), atol=1e-12)


def test_distress_logodds():
    p = np.array([[0.5, 0.2, 0.3]])
    d = distress_logodds(np.log(p), np.array([True, False, True]), np.ones(1, bool))
    assert d[0] == pytest.approx(np.log(0.8 / 0.2))


def test_fusion_tensors_reproduce_eq4():
    fd = toy_fusion()
    rng = np.random.default_rng(4)
    theta = {m: rng.normal(size=fd.Qbar[m].shape[1]) for m in fd.Qbar}
    c = rng.normal(size=fd.K)
    from emocare.convex.p3_fusion import fused_scores
    direct = sum((fd.Qbar[m] @ theta[m])[:, None] * fd.E[m] for m in fd.E) + c
    np.testing.assert_allclose(fused_scores(theta, c, fd), direct, atol=1e-12)


def test_evaluate_objective_at_product_rule():
    fd = toy_fusion()
    p = P3Params(rho=0.5, C_adj=0.0, eta=0.0, alpha=None, gamma=1.0)
    th = theta_ref(fd.dims())
    terms = evaluate_objective(th, np.zeros(fd.K), 0.0, fd, p)
    assert terms["reg"] == 0.0 and terms["viol_b"] == 0.0 and terms["viol_c"] == 0.0
    assert terms["objective"] == pytest.approx(0.5 * terms["avg_ce"] + 0.5 * max(terms["group_risk"].values()))


# P3 (NEEDS CVXPY)
@needs_cvxpy
@pytest.mark.parametrize("rho,alpha,use_q", [(0.0, None, False), (0.5, 0.3, True), (1.0, 0.2, True)])
def test_p3_feasible_and_better_than_product_rule(rho, alpha, use_q):
    fd = toy_fusion()
    p = P3Params(rho=rho, C_adj=0.5, eta=1.0 if alpha else 0.0, alpha=alpha, gamma=0.1, w_bar=3.0, use_quality=use_q)
    mdl = RobustFusion(p)
    prob, _, _ = mdl.build(fd)
    assert prob.is_dcp()
    mdl.fit(fd)
    terms = mdl.evaluate(fd)
    assert terms["viol_b"] < 1e-6 and terms["viol_c"] < 1e-6 and terms["viol_d"] < 1e-5
    assert terms["objective"] == pytest.approx(mdl.info["objective"], rel=1e-4, abs=1e-5)
    if not use_q:
        for m in mdl.theta:
            np.testing.assert_allclose(mdl.theta[m][1:], 0, atol=1e-7)
    # PRODUCT RULE IS FEASIBLE: THE OPTIMUM CANNOT BE WORSE
    ref = evaluate_objective(theta_ref(fd.dims()), np.zeros(fd.K), -1e3 if alpha else 0.0, fd, p)
    assert terms["objective"] <= ref["objective"] + 1e-6
    if rho > 0:
        assert sum(mdl.group_weights.values()) == pytest.approx(1.0, abs=1e-3)


@needs_cvxpy
def test_p3_learns_quality_slope():
    """In toy_fusion, logits are informative only when q_1 is high -> positive slope on q_1."""
    mdl = RobustFusion(P3Params(rho=0.0, eta=0.0, alpha=None, gamma=1e-3, w_bar=5.0)).fit(toy_fusion(n=2000))
    for m in mdl.theta:
        assert mdl.theta[m][1] > 0.5 and abs(mdl.theta[m][2]) < 0.5


@needs_cvxpy
def test_group_dro_equals_importance_weighting():
    from emocare.convex.group_dro import fit_group_dro_softmax, fit_importance_weighted, importance_weights_from_duals
    X, y = toy_classification(n=240, seed=5)
    g = np.random.default_rng(5).choice(["a", "b", "c"], 240, p=[0.6, 0.3, 0.1])
    X[g == "c"] += 1.5  # SHIFTED RARE GROUP
    W, b, duals = fit_group_dro_softmax(X, y, 3, g, lam=1e-2, rho=1.0)
    Wi, bi = fit_importance_weighted(X, y, 3, 1e-2, importance_weights_from_duals(g, duals, 1.0), backend="scipy")
    np.testing.assert_allclose(Wi, W, atol=1e-3)


# EVALUATION HELPERS
def test_marginal_groups_and_bootstrap():
    from emocare.eval.metrics import cluster_bootstrap, marginal_group_accuracy, summarize
    y = np.array([0, 0, 1, 1, 0, 1])
    pred = np.array([0, 1, 1, 1, 0, 0])
    groups = np.array(["<40|clean", "<40|noisy", ">=50|clean", ">=50|clean", "<40|clean", ">=50|noisy"])
    m = marginal_group_accuracy(y, pred, groups)
    assert m["age_band"] == {"<40": 2 / 3, ">=50": 2 / 3}
    assert m["condition"] == {"clean": 1.0, "noisy": 0.0}
    s = summarize(np.eye(2)[pred] * 0.9 + 0.05, y, groups)
    assert s["worst_condition"] == "noisy" and s["group_n"]["<40|clean"] == 2
    # CI OF A PER-CLUSTER CONSTANT STAYS IN ITS RANGE
    clusters = np.repeat(np.arange(10), 5)
    vals = np.repeat(np.linspace(0, 1, 10), 5)
    ci = cluster_bootstrap(lambda idx: {"mean": vals[idx].mean()}, clusters, B=300, seed=0)
    lo, hi = ci["mean"]
    assert 0.0 <= lo < 0.5 < hi <= 1.0


def test_fusion_subset():
    fd = toy_fusion(n=50)
    sub = fd.subset(np.arange(10, 20))
    assert sub.N == 10 and sub.B["a"].shape[0] == 10
    np.testing.assert_array_equal(sub.y, fd.y[10:20])
    np.testing.assert_array_equal(sub.E["v"], fd.E["v"][10:20])


def test_p1_cvxpy_failure_falls_back_to_same_objective(monkeypatch):
    import emocare.convex.p1_classifier as p1

    def boom(*a, **k):
        raise RuntimeError("Solver 'CLARABEL' failed")
    monkeypatch.setattr(p1, "_fit_cvxpy", boom)
    X, y = toy_classification()
    W, b = p1.fit_softmax(X, y, 3, 1e-2, backend="cvxpy")
    Ws, bs = p1.fit_softmax(X, y, 3, 1e-2, backend="scipy")
    np.testing.assert_allclose(W, Ws, atol=1e-8)
    np.testing.assert_allclose(b, bs, atol=1e-8)


def test_np_threshold_meets_constraint_d():
    from emocare.eval.metrics import np_threshold
    rng = np.random.default_rng(0)
    r = rng.normal(0, 2, 500)
    dist = rng.uniform(size=500) < 0.4
    r[dist] += 2
    for alpha in (0.05, 0.25, 0.5):
        tau = np_threshold(r, dist, alpha)
        sur = np.mean(np.maximum(0, 1 + r[~dist] - tau))
        assert sur <= alpha + 1e-6 and np.mean(np.maximum(0, 1 + r[~dist] - (tau - 1e-3))) > alpha - 1e-6
        assert np.mean(r[~dist] > tau) <= alpha  # HINGE BOUNDS THE 0-1 FALSE-ALARM RATE
