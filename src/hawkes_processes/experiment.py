"""The honest experiment: one recovery baseline, three ways to hallucinate
criticality, and a takeaway table that reports rejection RATES across seeds
rather than a cherry-picked single run.

Every input has a KNOWN truth, so the bias of each estimate is a fact, not
an interpretation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .events import two_exp_hawkes, useasonal_poisson
from .fit import fit
from .gof import gof
from .simulate import simulate_thinning


def recovery(T: float = 1000.0, seed: int = 0) -> dict:
    """The machinery works: simulate with known params, fit, recover."""
    mu, alpha, beta = 0.5, 0.6, 1.2  # n = 0.5
    times = simulate_thinning(mu, alpha, beta, T, seed=seed)
    return _row("genuine Hawkes", 0.5, times, T)


def seasonality(T: float = 500.0, seed: int = 0) -> dict:
    """(a) A U-shaped inhomogeneous POISSON process — zero self-excitation —
    fitted as a Hawkes. The deterministic intensity pattern masquerades as
    branching."""
    times = useasonal_poisson(base=1.5, amplitude=3.0, T=T, seed=seed)
    return _row("U-shaped Poisson (seasonality)", 0.0, times, T)


def misspecified_kernel(T: float = 1500.0, seed: int = 0) -> dict:
    """(c) A two-timescale (power-law-ish) kernel — true n = 0.7 with fast
    (beta=20) and slow (beta=0.02) components — fitted with one exponential."""
    times = two_exp_hawkes(mu=0.3, n1=0.3, beta1=20.0, n2=0.4, beta2=0.02,
                           T=T, seed=seed)
    return _row("two-exp kernel, single-exp fit", 0.7, times, T)


def _row(setup: str, true_n: float, times: np.ndarray, T: float) -> dict:
    f = fit(times, T)
    g = gof(times, f.mu, f.alpha, f.beta)
    return {"setup": setup, "true_n": true_n, "n_hat": f.n,
            "ks_p": g.p_value, "lb_p": g.lb_p_value, "verdict": g.verdict,
            "events": f.n_events}


def finite_sample(
    T_grid: tuple[float, ...] = (50.0, 100.0, 200.0, 400.0, 800.0),
    reps: int = 8,
    seed: int = 0,
) -> pd.DataFrame:
    """(b) Genuine Hawkes with n = 0.8, truncated to short windows: the
    finite-sample distribution of n_hat as a function of window length."""
    mu, alpha, beta = 0.2, 0.64, 0.8  # n = 0.8, stationary rate 1.0
    rows = []
    for T in T_grid:
        n_hats = []
        for r in range(reps):
            times = simulate_thinning(mu, alpha, beta, T, seed=seed + 1000 * r + int(T))
            if times.size < 10:
                continue
            n_hats.append(fit(times, T).n)
        rows.append({"T": T, "mean_n_hat": float(np.mean(n_hats)),
                     "sd_n_hat": float(np.std(n_hats, ddof=1)),
                     "max_n_hat": float(np.max(n_hats)),
                     "reps": len(n_hats), "true_n": alpha / beta})
    return pd.DataFrame(rows)


def takeaway_table(seeds: int = 8, seed0: int = 0) -> pd.DataFrame:
    """Each setup run across `seeds` independent seeds; per setup: the true n,
    the median and worst n_hat, and how often each diagnostic actually rejects.

    reject rates near 0 on artifact rows are the point: within the model
    class, these artifacts are (mostly) statistically invisible.
    """
    out = []
    for maker in (recovery, seasonality, misspecified_kernel):
        rows = pd.DataFrame([maker(seed=seed0 + s) for s in range(seeds)])
        out.append({
            "setup": rows["setup"].iloc[0],
            "true_n": rows["true_n"].iloc[0],
            "median_n_hat": float(rows["n_hat"].median()),
            "max_n_hat": float(rows["n_hat"].max()),
            "ks_reject_rate": float((rows["ks_p"] < 0.05).mean()),
            "lb_reject_rate": float((rows["lb_p"] < 0.05).mean()),
            "mean_events": float(rows["events"].mean()),
        })
    return pd.DataFrame(out)
