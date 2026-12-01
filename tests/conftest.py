import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import cvxpy  # noqa: F401
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

needs_cvxpy = pytest.mark.skipif(not HAS_CVXPY, reason="cvxpy not installed")


def toy_classification(n=300, d=5, K=3, seed=0, sep=2.0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, sep, (K, d))
    y = rng.integers(0, K, n)
    X = mu[y] + rng.normal(0, 1, (n, d))
    return X, y


def toy_fusion(n=400, K=4, seed=0):
    """FusionData with two modalities whose reliability depends on q."""
    from emocare.convex.evidence import build_fusion_data
    from scipy.special import log_softmax
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    groups = rng.choice(["g0", "g1", "g2"], n, p=[0.6, 0.3, 0.1])
    Q, u, avail = {}, {}, {}
    for m, base in (("a", 2.0), ("v", 1.5)):
        q = rng.uniform(0, 1, (n, 2))
        signal = base * q[:, 0]  # GOOD QUALITY -> INFORMATIVE LOGITS
        z = rng.normal(0, 1, (n, K))
        z[np.arange(n), y] += signal
        u[m] = log_softmax(z, axis=1)
        Q[m] = q
        avail[m] = rng.uniform(size=n) > 0.1
    distress = np.zeros(K, bool)
    distress[:2] = True
    return build_fusion_data(u, Q, avail, y, groups, distress)
