"""Goodness-of-fit via the time-rescaling theorem.

If events truly follow the fitted intensity, the compensator-transformed
inter-event times Delta_i = Lambda(t_i) - Lambda(t_{i-1}) are iid Exp(1)
(Brown et al. 2002). "iid Exp(1)" is TWO claims, and both get tested:

* marginal: KS against Exp(1). This is the test everyone quotes — and, as
  the experiment in this repo shows, it has almost no power against real
  misspecification, because the MLE bends (mu, alpha, beta) until the
  marginal looks right.
* independence: Ljung-Box on the autocorrelations of the rescaled times.
  Misspecification leaves serial structure the marginal test cannot see;
  this is where artifacts actually get caught.

A fit passes only if it survives both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .likelihood import compensator


@dataclass(frozen=True)
class GofResult:
    ks_stat: float
    p_value: float  # marginal KS vs Exp(1)
    lb_stat: float
    lb_p_value: float  # Ljung-Box independence of the rescaled times
    deltas: np.ndarray  # rescaled inter-event times, should be iid Exp(1)

    @property
    def verdict(self) -> str:
        return "PASS" if min(self.p_value, self.lb_p_value) >= 0.05 else "REJECT"

    def summary(self) -> str:
        return (f"time-rescaling KS vs Exp(1): stat = {self.ks_stat:.4f}, "
                f"p = {self.p_value:.4f}; Ljung-Box independence: "
                f"p = {self.lb_p_value:.4f}  [{self.verdict}]")


def rescaled_times(
    times: np.ndarray, mu: float, alpha: float, beta: float
) -> np.ndarray:
    """Delta_i = Lambda(t_i) - Lambda(t_{i-1}), with Lambda(t_0) = 0."""
    lam = compensator(times, mu, alpha, beta)
    return np.diff(np.concatenate(([0.0], lam)))


def ks_exp1(deltas: np.ndarray) -> tuple[float, float]:
    """Kolmogorov-Smirnov test of the rescaled times against Exp(1)."""
    stat, p = stats.kstest(deltas, "expon")
    return float(stat), float(p)


def ljung_box(deltas: np.ndarray, lags: int = 10) -> tuple[float, float]:
    """Ljung-Box Q on the autocorrelations of the rescaled times.

    Under a correct model the Delta_i are independent, so Q ~ chi2(lags).
    """
    x = np.asarray(deltas, dtype=float) - deltas.mean()
    n = x.size
    denom = float(x @ x)
    q = 0.0
    for k in range(1, lags + 1):
        rho_k = float(x[k:] @ x[:-k]) / denom
        q += rho_k**2 / (n - k)
    q *= n * (n + 2)
    return float(q), float(stats.chi2.sf(q, df=lags))


def gof(times: np.ndarray, mu: float, alpha: float, beta: float) -> GofResult:
    deltas = rescaled_times(times, mu, alpha, beta)
    stat, p = ks_exp1(deltas)
    lb_stat, lb_p = ljung_box(deltas)
    return GofResult(ks_stat=stat, p_value=p, lb_stat=lb_stat,
                     lb_p_value=lb_p, deltas=deltas)


def qq_points(deltas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(theoretical, empirical) Exp(1) quantiles for a Q-Q plot."""
    empirical = np.sort(deltas)
    k = empirical.size
    theoretical = -np.log(1.0 - (np.arange(1, k + 1) - 0.5) / k)
    return theoretical, empirical
