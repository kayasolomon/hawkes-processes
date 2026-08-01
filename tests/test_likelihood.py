from __future__ import annotations

import numpy as np
import pytest

from hawkes_processes.likelihood import (
    compensator,
    excitation_sums,
    intensity,
    log_likelihood,
    naive_log_likelihood,
)


def test_intensity_by_hand(hand_params):
    # lambda(2.5) = 0.5 + 0.3 (e^{-2*1.5} + e^{-2*0.5})
    #             = 0.5 + 0.3 (0.0497871 + 0.3678794) = 0.6252999
    mu, alpha, beta = hand_params
    lam = intensity(2.5, np.array([1.0, 2.0]), mu, alpha, beta)
    assert lam[0] == pytest.approx(0.6252999, abs=1e-6)


def test_intensity_before_first_event_is_mu(hand_params):
    mu, alpha, beta = hand_params
    assert intensity(0.5, np.array([1.0, 2.0]), mu, alpha, beta)[0] == pytest.approx(mu)


def test_excitation_sums_by_hand():
    # beta = 2, times 1,2,3: R = [0, e^{-2}, e^{-2}(1 + e^{-2})]
    R = excitation_sums(np.array([1.0, 2.0, 3.0]), 2.0)
    np.testing.assert_allclose(R, [0.0, 0.1353353, 0.1536510], atol=1e-6)


def test_single_event_log_likelihood_by_hand(hand_params):
    # ll = ln(0.5) - 0.5*2 - 0.15 (1 - e^{-2}) = -1.8228469
    mu, alpha, beta = hand_params
    ll = log_likelihood(mu, alpha, beta, np.array([1.0]), 2.0)
    assert ll == pytest.approx(-1.8228469, abs=1e-6)


def test_recursion_equals_naive_double_sum(hand_params):
    mu, alpha, beta = hand_params
    rng = np.random.default_rng(5)
    times = np.sort(rng.uniform(0.0, 20.0, size=12))
    fast = log_likelihood(mu, alpha, beta, times, 21.0)
    slow = naive_log_likelihood(mu, alpha, beta, times, 21.0)
    assert fast == pytest.approx(slow, rel=1e-12)


def test_empty_window(hand_params):
    mu, alpha, beta = hand_params
    assert log_likelihood(mu, alpha, beta, np.array([]), 3.0) == pytest.approx(-1.5)


def test_compensator_by_hand(hand_params):
    # Lambda(1) = 0.5; Lambda(2) = 1.0 + 0.15 (1 - e^{-2}) = 1.1296997
    mu, alpha, beta = hand_params
    lam = compensator(np.array([1.0, 2.0]), mu, alpha, beta)
    np.testing.assert_allclose(lam, [0.5, 1.1296997], atol=1e-6)


def test_compensator_is_increasing(hand_params):
    mu, alpha, beta = hand_params
    rng = np.random.default_rng(2)
    times = np.sort(rng.uniform(0.0, 50.0, size=40))
    assert np.all(np.diff(compensator(times, mu, alpha, beta)) > 0)
