from __future__ import annotations

import numpy as np

from hawkes_processes.gof import gof, ks_exp1, ljung_box, qq_points, rescaled_times
from hawkes_processes.simulate import simulate_thinning


def test_exp1_sample_passes_ks():
    rng = np.random.default_rng(0)
    stat, p = ks_exp1(rng.exponential(1.0, size=2000))
    assert p > 0.05


def test_uniform_sample_fails_ks():
    rng = np.random.default_rng(0)
    stat, p = ks_exp1(rng.uniform(0.0, 2.0, size=2000))
    assert p < 1e-6


def test_true_parameters_pass_time_rescaling():
    """Rescaling a genuine Hawkes with its TRUE parameters must look Exp(1)."""
    mu, alpha, beta, T = 0.5, 0.6, 1.2, 800.0
    times = simulate_thinning(mu, alpha, beta, T, seed=3)
    g = gof(times, mu, alpha, beta)
    assert g.p_value > 0.01
    assert g.verdict == "PASS"
    # Rescaled times should average ~1 (they are Exp(1)).
    assert abs(g.deltas.mean() - 1.0) < 0.1


def test_rescaled_times_positive():
    times = simulate_thinning(0.5, 0.6, 1.2, 200.0, seed=1)
    deltas = rescaled_times(times, 0.5, 0.6, 1.2)
    assert deltas.size == times.size
    assert np.all(deltas > 0)


def test_ljung_box_iid_passes():
    rng = np.random.default_rng(7)
    stat, p = ljung_box(rng.exponential(1.0, size=2000))
    assert p > 0.05


def test_ljung_box_autocorrelated_rejects():
    rng = np.random.default_rng(6)
    eps = rng.standard_normal(2000)
    ar = np.empty(2000)
    ar[0] = eps[0]
    for i in range(1, 2000):  # AR(1) with strong persistence
        ar[i] = 0.5 * ar[i - 1] + eps[i]
    stat, p = ljung_box(ar)
    assert p < 1e-10


def test_qq_points_monotone():
    rng = np.random.default_rng(4)
    theo, emp = qq_points(rng.exponential(1.0, size=500))
    assert np.all(np.diff(theo) > 0)
    assert np.all(np.diff(emp) >= 0)
    assert theo.size == emp.size == 500
