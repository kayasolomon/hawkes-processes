from __future__ import annotations

import numpy as np
import pytest

from hawkes_processes.simulate import (
    expected_count,
    simulate_cluster,
    simulate_thinning,
)

MU, ALPHA, BETA, T = 0.5, 0.5, 1.0, 200.0  # n = 0.5, expectation ~ 200


def _mean_count(simulator, n_seeds: int = 20) -> float:
    return float(np.mean([simulator(MU, ALPHA, BETA, T, seed=s).size
                          for s in range(n_seeds)]))


def test_thinning_mean_count_matches_theory():
    mean = _mean_count(simulate_thinning)
    assert mean == pytest.approx(expected_count(MU, ALPHA, BETA, T), rel=0.08)


def test_cluster_mean_count_matches_theory():
    mean = _mean_count(simulate_cluster)
    assert mean == pytest.approx(expected_count(MU, ALPHA, BETA, T), rel=0.08)


def test_two_algorithms_agree():
    """Independent implementations of the same law: means must agree."""
    a = _mean_count(simulate_thinning)
    b = _mean_count(simulate_cluster)
    assert a == pytest.approx(b, rel=0.08)


def test_events_sorted_and_in_window():
    for sim in (simulate_thinning, simulate_cluster):
        t = sim(MU, ALPHA, BETA, T, seed=3)
        assert np.all(np.diff(t) >= 0)
        assert t.min() >= 0 and t.max() <= T


def test_alpha_zero_is_poisson():
    t = simulate_thinning(1.0, 0.0, 1.0, 500.0, seed=1)
    assert t.size == pytest.approx(500, rel=0.1)


def test_parameter_validation():
    with pytest.raises(ValueError):
        simulate_thinning(0.0, 0.5, 1.0, 10.0)
    with pytest.raises(ValueError):
        simulate_cluster(0.5, 1.5, 1.0, 10.0)  # n >= 1
