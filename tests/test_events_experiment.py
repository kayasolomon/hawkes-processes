from __future__ import annotations

import numpy as np
import pytest

from hawkes_processes.events import (
    exceedance_times,
    synthetic_returns,
    two_exp_hawkes,
    useasonal_poisson,
)
from hawkes_processes.experiment import (
    finite_sample,
    misspecified_kernel,
    recovery,
    seasonality,
)


def test_exceedance_times_constructed():
    r = np.array([0.1, 0.1, 5.0, 0.1, -4.0, 0.1, 0.1, 0.1, 0.1, 0.1])
    times, T = exceedance_times(r, quantile=0.8)
    np.testing.assert_allclose(times, [2.5, 4.5])
    assert T == 10.0


def test_synthetic_returns_reproducible():
    a, b = synthetic_returns(500, seed=1), synthetic_returns(500, seed=1)
    np.testing.assert_array_equal(a, b)


def test_useasonal_poisson_count():
    # mean rate = base (1 + amplitude/3) = 1.5 * 2 = 3 -> ~900 on T=300
    t = useasonal_poisson(base=1.5, amplitude=3.0, T=300.0, seed=0)
    assert t.size == pytest.approx(900, rel=0.15)
    assert np.all((t >= 0) & (t <= 300.0))


def test_two_exp_hawkes_count():
    # stationary rate mu / (1 - n1 - n2) = 0.4 / 0.4 = 1.0
    t = two_exp_hawkes(0.4, 0.4, 5.0, 0.2, 0.2, T=400.0, seed=0)
    assert t.size == pytest.approx(400, rel=0.25)
    assert np.all(np.diff(t) >= 0)
    with pytest.raises(ValueError):
        two_exp_hawkes(0.4, 0.6, 5.0, 0.4, 0.2, T=10.0)


def test_recovery_smoke():
    row = recovery(T=400.0, seed=1)
    assert row["true_n"] == 0.5
    assert np.isfinite(row["n_hat"]) and np.isfinite(row["ks_p"])


def test_seasonality_smoke():
    row = seasonality(T=200.0, seed=1)
    assert row["true_n"] == 0.0
    assert 0.0 <= row["n_hat"] <= 1.0


def test_misspecified_kernel_smoke():
    row = misspecified_kernel(T=300.0, seed=1)
    assert row["true_n"] == 0.7
    assert np.isfinite(row["n_hat"]) and np.isfinite(row["ks_p"])
    assert np.isfinite(row["lb_p"])


def test_finite_sample_smoke():
    df = finite_sample(T_grid=(50.0, 100.0), reps=2, seed=1)
    assert list(df["T"]) == [50.0, 100.0]
    assert np.isfinite(df["mean_n_hat"]).all()
