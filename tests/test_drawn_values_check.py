"""Pure parts of scripts/drawn_values_check.py (no model needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import drawn_values_check as dv  # noqa: E402


def test_combine_formula():
    beta = np.array([0.10, 0.20, -0.30])
    se_b = np.array([0.1, 0.2, 0.1])
    psi = np.array([0.5, 0.0, 1.0])
    psi_se = np.array([0.2, 0.1, 0.3])
    kappa, tau = 0.4, 0.05
    use = np.array([True, True, False])
    out = dv.combine(beta, se_b, psi, psi_se, kappa, tau, use)
    v0 = (0.4 * 0.2) ** 2 + 0.05 ** 2
    exp0 = (0.10 / 0.01 + 0.4 * 0.5 / v0) / (1 / 0.01 + 1 / v0)
    assert np.isclose(out[0], exp0)
    assert out[2] == beta[2]                       # not used: keeps beta
    assert beta[1] > out[1] > 0                    # shrunk toward kappa*psi = 0


def test_recentre_mean_zero_on_train():
    d_train = np.array([0.1, 0.3, 0.2])
    assert np.isclose(dv.recentre(d_train, d_train).mean(), 0.0)
    assert np.allclose(dv.recentre(d_train, np.array([0.2])), [0.0])


def test_turn_bucket():
    assert list(dv.turn_bucket(np.array([3, 5, 6, 12, 20]))) == [0, 0, 1, 7, 7]


def test_logloss():
    y = np.array([1, 0])
    ll = dv.logloss(y, np.array([0.0, 0.0]))
    assert np.allclose(ll, np.log(2))
    assert np.isfinite(dv.logloss(np.array([1]), np.array([-100.0]))).all()


def test_cluster_ci_toy():
    clusters = np.repeat(np.arange(200), 3)
    rng = np.random.default_rng(0)
    gain = rng.normal(0.5, 0.2, len(clusters))
    m, lo, hi = dv.cluster_ci(clusters, gain, level=0.975, reps=500)
    assert np.isclose(m, gain.mean())
    assert 0.4 < lo < m < hi < 0.6
    zero = dv.cluster_ci(clusters, np.zeros(len(clusters)), reps=50)
    assert zero == (0.0, 0.0, 0.0)
    # deterministic given the seed
    assert dv.cluster_ci(clusters, gain, reps=200) == dv.cluster_ci(clusters, gain, reps=200)
