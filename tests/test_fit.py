from __future__ import annotations

import numpy as np
import pytest

from hawkes_processes.fit import fit
from hawkes_processes.gof import gof
from hawkes_processes.simulate import simulate_thinning


def test_recovery_of_known_parameters():
    """The centrepiece baseline: simulate with known params, fit, recover."""
    mu, alpha, beta, T = 0.5, 0.6, 1.2, 1500.0  # n = 0.5
    times = simulate_thinning(mu, alpha, beta, T, seed=42)
    f = fit(times, T)
    assert f.n == pytest.approx(0.5, abs=0.08)
    assert f.mu == pytest.approx(mu, rel=0.25)
    assert f.beta == pytest.approx(beta, rel=0.35)
    assert f.se["n"] > 0


def test_homogeneous_poisson_gives_near_zero_branching():
    times = simulate_thinning(1.0, 0.0, 1.0, 800.0, seed=7)  # pure Poisson
    f = fit(times, 800.0)
    assert f.n < 0.15
    assert gof(times, f.mu, f.alpha, f.beta).p_value > 0.01


def test_loglik_at_optimum_beats_neighbours():
    times = simulate_thinning(0.5, 0.6, 1.2, 400.0, seed=9)
    f = fit(times, 400.0)
    from hawkes_processes.likelihood import log_likelihood

    for bump in (0.9, 1.1):
        assert f.loglik >= log_likelihood(
            f.mu * bump, f.alpha, f.beta, times, 400.0
        ) - 1e-6


def test_fit_input_validation():
    with pytest.raises(ValueError, match="at least 5"):
        fit(np.array([1.0, 2.0]), 10.0)
    with pytest.raises(ValueError, match="T must be"):
        fit(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 4.0)
