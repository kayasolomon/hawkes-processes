"""Univariate exponential-kernel Hawkes processes, with honest diagnostics."""

from .events import (
    exceedance_times,
    synthetic_returns,
    two_exp_hawkes,
    useasonal_poisson,
)
from .fit import FitResult, fit
from .gof import GofResult, gof, ks_exp1, ljung_box, qq_points, rescaled_times
from .likelihood import (
    compensator,
    excitation_sums,
    intensity,
    log_likelihood,
    naive_log_likelihood,
)
from .simulate import expected_count, simulate_cluster, simulate_thinning

__version__ = "0.1.0"

__all__ = [
    "FitResult",
    "GofResult",
    "compensator",
    "excitation_sums",
    "exceedance_times",
    "expected_count",
    "fit",
    "gof",
    "intensity",
    "ks_exp1",
    "ljung_box",
    "log_likelihood",
    "naive_log_likelihood",
    "qq_points",
    "rescaled_times",
    "simulate_cluster",
    "simulate_thinning",
    "synthetic_returns",
    "two_exp_hawkes",
    "useasonal_poisson",
]
