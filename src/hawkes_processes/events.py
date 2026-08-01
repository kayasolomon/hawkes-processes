"""Event generators: the application demo and the spurious-criticality inputs.

Everything here is synthetic. The exceedance extractor turns a price series
into event times (the vol-clustering story, honestly framed as descriptive);
the inhomogeneous Poisson and two-exponential generators are the controlled
inputs for the "how to hallucinate criticality" experiment.
"""

from __future__ import annotations

import numpy as np


def synthetic_returns(n: int = 5000, seed: int = 0) -> np.ndarray:
    """Stochastic-volatility returns (log-vol OU) — clustered but NOT Hawkes.

    There is no self-excitation in this generator; any Hawkes fit to its
    exceedances is a description of volatility clustering, not proof of it.
    """
    rng = np.random.default_rng(seed)
    h = np.empty(n)
    h[0] = -1.0
    for t in range(1, n):  # h_t: log volatility, mean-reverting
        h[t] = h[t - 1] + 0.05 * (-1.0 - h[t - 1]) + 0.25 * rng.standard_normal()
    return np.exp(h) * rng.standard_normal(n)


def exceedance_times(
    returns: np.ndarray, quantile: float = 0.95, dt: float = 1.0
) -> tuple[np.ndarray, float]:
    """Times where |return| exceeds its own empirical quantile; (times, T)."""
    r = np.abs(np.asarray(returns, dtype=float))
    threshold = np.quantile(r, quantile)
    idx = np.flatnonzero(r > threshold)
    return (idx + 0.5) * dt, returns.size * dt


def useasonal_poisson(
    base: float, amplitude: float, T: float, seed: int = 0
) -> np.ndarray:
    """Inhomogeneous Poisson with a U-shaped deterministic intensity
    lambda(t) = base * (1 + amplitude * (2t/T - 1)^2) — an intraday-
    seasonality stand-in with NO self-excitation whatsoever."""
    rng = np.random.default_rng(seed)
    lam_max = base * (1.0 + amplitude)
    candidates = np.sort(rng.uniform(0.0, T, size=rng.poisson(lam_max * T)))
    lam = base * (1.0 + amplitude * (2.0 * candidates / T - 1.0) ** 2)
    return candidates[rng.random(candidates.size) < lam / lam_max]


def two_exp_hawkes(
    mu: float, n1: float, beta1: float, n2: float, beta2: float,
    T: float, seed: int = 0,
) -> np.ndarray:
    """Hawkes with a two-timescale kernel phi(t) = n1 b1 e^{-b1 t} + n2 b2 e^{-b2 t}
    (branching ratio n1 + n2), via the cluster representation. A power-law-ish
    kernel that a single-exponential fit misspecifies."""
    if n1 + n2 >= 1.0:
        raise ValueError("need n1 + n2 < 1")
    rng = np.random.default_rng(seed)
    todo = list(rng.uniform(0.0, T, size=rng.poisson(mu * T)))
    out: list[float] = []
    p_fast = n1 / (n1 + n2)
    while todo:
        parent = todo.pop()
        out.append(parent)
        for _ in range(rng.poisson(n1 + n2)):
            beta = beta1 if rng.random() < p_fast else beta2
            child = parent + rng.exponential(1.0 / beta)
            if child <= T:
                todo.append(child)
    return np.sort(np.asarray(out))
