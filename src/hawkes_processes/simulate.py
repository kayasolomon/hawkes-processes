"""Exact simulation of the univariate exponential-kernel Hawkes process.

Intensity: lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta (t - t_i)),
branching ratio n = alpha / beta (stationary iff n < 1).

Two independent algorithms are implemented on purpose — Ogata's modified
thinning and the immigrant-offspring (cluster) representation — so each can
cross-check the other in tests. If they disagree, one of them is wrong.
"""

from __future__ import annotations

import numpy as np


def simulate_thinning(
    mu: float, alpha: float, beta: float, T: float, seed: int = 0
) -> np.ndarray:
    """Ogata (1981) modified thinning. Exact; returns sorted event times in [0, T].

    Between events the intensity only decays, so lambda at the current time
    is a valid upper bound for the next candidate draw.
    """
    _validate(mu, alpha, beta)
    rng = np.random.default_rng(seed)
    times: list[float] = []
    t = 0.0
    excite = 0.0  # lambda(t+) - mu, decays exponentially between events
    while True:
        upper = mu + excite
        w = rng.exponential(1.0 / upper)
        t += w
        if t > T:
            break
        excite *= np.exp(-beta * w)
        if rng.random() * upper <= mu + excite:  # accept with prob lambda(t)/upper
            times.append(t)
            excite += alpha
    return np.asarray(times)


def simulate_cluster(
    mu: float, alpha: float, beta: float, T: float, seed: int = 0
) -> np.ndarray:
    """Immigrant-offspring representation (Hawkes & Oakes 1974).

    Immigrants arrive as Poisson(mu) on [0, T]; every event independently
    spawns Poisson(n) children at Exp(beta) delays, recursively; children
    landing beyond T are discarded (which is exactly the truncated law).
    """
    _validate(mu, alpha, beta)
    if alpha / beta >= 1.0:
        raise ValueError("cluster representation needs n = alpha/beta < 1")
    rng = np.random.default_rng(seed)
    n = alpha / beta
    immigrants = rng.uniform(0.0, T, size=rng.poisson(mu * T))
    todo = list(immigrants)
    out: list[float] = []
    while todo:
        parent = todo.pop()
        out.append(parent)
        for _ in range(rng.poisson(n)):
            child = parent + rng.exponential(1.0 / beta)
            if child <= T:
                todo.append(child)
    return np.sort(np.asarray(out))


def expected_count(mu: float, alpha: float, beta: float, T: float) -> float:
    """Stationary approximation E[N(0,T)] ~ mu T / (1 - n) (slightly high on
    short windows because the process starts empty)."""
    return mu * T / (1.0 - alpha / beta)


def _validate(mu: float, alpha: float, beta: float) -> None:
    if mu <= 0 or beta <= 0 or alpha < 0:
        raise ValueError("need mu > 0, beta > 0, alpha >= 0")
