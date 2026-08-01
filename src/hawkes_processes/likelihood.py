"""Exact log-likelihood, intensity and compensator for the exponential kernel.

The log-likelihood uses the O(N) recursion (Ozaki 1979)

    R_1 = 0,   R_i = exp(-beta (t_i - t_{i-1})) * (1 + R_{i-1}),

where R_i = sum_{j<i} exp(-beta (t_i - t_j)), so

    ll = sum_i log(mu + alpha R_i) - mu T - (alpha/beta) sum_i (1 - e^{-beta(T-t_i)}).

The naive O(N^2) double sum is kept alongside purely so tests can prove the
recursion agrees with it.
"""

from __future__ import annotations

import numpy as np


def excitation_sums(times: np.ndarray, beta: float) -> np.ndarray:
    """R_i = sum_{j < i} exp(-beta (t_i - t_j)) via the O(N) recursion."""
    t = np.asarray(times, dtype=float)
    R = np.zeros(t.size)
    decays = np.exp(-beta * np.diff(t))
    for i in range(1, t.size):
        R[i] = decays[i - 1] * (1.0 + R[i - 1])
    return R


def log_likelihood(
    mu: float, alpha: float, beta: float, times: np.ndarray, T: float
) -> float:
    """Exact log-likelihood of ordered event times on [0, T]."""
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return -mu * T
    R = excitation_sums(t, beta)
    point_term = np.log(mu + alpha * R).sum()
    compensator_term = mu * T + (alpha / beta) * (1.0 - np.exp(-beta * (T - t))).sum()
    return float(point_term - compensator_term)


def naive_log_likelihood(
    mu: float, alpha: float, beta: float, times: np.ndarray, T: float
) -> float:
    """O(N^2) double-sum reference implementation — tests only."""
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return -mu * T
    point = 0.0
    for i in range(t.size):
        lam = mu + alpha * np.exp(-beta * (t[i] - t[:i])).sum()
        point += np.log(lam)
    comp = mu * T + (alpha / beta) * (1.0 - np.exp(-beta * (T - t))).sum()
    return float(point - comp)


def intensity(
    s: float | np.ndarray, times: np.ndarray, mu: float, alpha: float, beta: float
) -> np.ndarray:
    """lambda(s) evaluated at one or many time points (events strictly before s)."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    t = np.asarray(times, dtype=float)
    out = np.full(s.size, mu)
    for k, sk in enumerate(s):
        past = t[t < sk]
        if past.size:
            out[k] += alpha * np.exp(-beta * (sk - past)).sum()
    return out


def compensator(
    times: np.ndarray, mu: float, alpha: float, beta: float
) -> np.ndarray:
    """Lambda(t_i) = mu t_i + (alpha/beta) sum_{j<i} (1 - e^{-beta (t_i - t_j)}).

    Uses sum_{j<i} (1 - e^{-beta(t_i - t_j)}) = (i - 1) - R_i, with R_i from
    the same O(N) recursion as the likelihood.
    """
    t = np.asarray(times, dtype=float)
    R = excitation_sums(t, beta)
    counts = np.arange(t.size, dtype=float)  # i - 1 for the i-th event (0-based)
    return mu * t + (alpha / beta) * (counts - R)
