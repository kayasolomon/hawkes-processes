"""Maximum-likelihood fitting with stationarity enforced by construction.

The optimiser works in (mu, n, beta) with n = alpha/beta bounded below 1, so
every candidate during the search is a stationary Hawkes process; alpha is
recovered as n * beta. Multiple starts guard against the likelihood's flat
ridges; standard errors come from the finite-difference Hessian at the
optimum (inverse observed information).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .likelihood import log_likelihood

BOUNDS = [(1e-6, 1e4), (1e-6, 0.995), (1e-4, 1e4)]  # mu, n, beta


@dataclass(frozen=True)
class FitResult:
    mu: float
    alpha: float
    beta: float
    n: float  # branching ratio alpha / beta
    loglik: float
    n_events: int
    T: float
    converged: bool
    se: dict = field(default_factory=dict)  # standard errors for mu, n, beta

    def summary(self) -> str:
        lines = [
            f"events: {self.n_events}   window T = {self.T:g}   "
            f"log-likelihood = {self.loglik:.2f}",
            f"mu    = {self.mu:.4f}  (se {self.se.get('mu', float('nan')):.4f})",
            f"alpha = {self.alpha:.4f}",
            f"beta  = {self.beta:.4f}  (se {self.se.get('beta', float('nan')):.4f})",
            f"n     = {self.n:.4f}  (se {self.se.get('n', float('nan')):.4f})"
            "   <- branching ratio",
        ]
        if not self.converged:
            lines.append("WARNING: optimiser did not report convergence")
        return "\n".join(lines)


def _neg_ll(x: np.ndarray, times: np.ndarray, T: float) -> float:
    mu, n, beta = x
    return -log_likelihood(mu, n * beta, beta, times, T)


def _hessian_se(x: np.ndarray, times: np.ndarray, T: float) -> dict:
    """Standard errors from the finite-difference observed information."""
    k = x.size
    h = np.maximum(1e-4, 1e-3 * np.abs(x))
    H = np.zeros((k, k))
    f0 = _neg_ll(x, times, T)
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            if i == j:
                H[i, i] = (_neg_ll(x + ei, times, T) - 2 * f0
                           + _neg_ll(x - ei, times, T)) / h[i] ** 2
            else:
                H[i, j] = H[j, i] = (
                    _neg_ll(x + ei + ej, times, T) - _neg_ll(x + ei - ej, times, T)
                    - _neg_ll(x - ei + ej, times, T) + _neg_ll(x - ei - ej, times, T)
                ) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        ses = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:  # singular information: SEs unavailable
        ses = np.full(k, np.nan)
    return {"mu": ses[0], "n": ses[1], "beta": ses[2]}


def fit(times: np.ndarray, T: float, starts: list | None = None) -> FitResult:
    """MLE for (mu, alpha, beta) from ordered event times on [0, T]."""
    times = np.asarray(times, dtype=float)
    if times.size < 5:
        raise ValueError("need at least 5 events to fit")
    if T <= times.max():
        raise ValueError("T must be at least the last event time")
    rate = times.size / T
    if starts is None:
        starts = [
            (0.5 * rate, 0.5, 1.0),
            (0.8 * rate, 0.2, 3.0),
            (0.2 * rate, 0.8, 0.5),
        ]
    best = None
    for x0 in starts:
        res = minimize(_neg_ll, np.asarray(x0, dtype=float), args=(times, T),
                       method="L-BFGS-B", bounds=BOUNDS)
        if best is None or res.fun < best.fun:
            best = res
    mu, n, beta = best.x
    return FitResult(
        mu=float(mu), alpha=float(n * beta), beta=float(beta), n=float(n),
        loglik=float(-best.fun), n_events=int(times.size), T=float(T),
        converged=bool(best.success), se=_hessian_se(best.x, times, T),
    )
