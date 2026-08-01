"""Matplotlib figures written to reports/ (all PNG, Agg backend, no display)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .gof import qq_points  # noqa: E402
from .likelihood import intensity  # noqa: E402


def _ensure(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_intensity(times: np.ndarray, mu: float, alpha: float, beta: float,
                   T: float, path: str | Path, max_span: float = 100.0) -> Path:
    """lambda(t) with event ticks, over (at most) the first max_span of the window."""
    path = _ensure(path)
    span = min(T, max_span)
    grid = np.linspace(0.0, span, 2000)
    lam = intensity(grid, times, mu, alpha, beta)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(grid, lam, lw=0.9)
    shown = times[times <= span]
    ax.plot(shown, np.full(shown.size, -0.05 * lam.max()), "|", ms=8, color="k")
    ax.set_xlabel("time")
    ax.set_ylabel(r"$\lambda(t)$")
    ax.set_title(f"Hawkes intensity path (first {span:g} of T={T:g}; ticks = events)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_qq(deltas: np.ndarray, path: str | Path, title: str) -> Path:
    """Q-Q of rescaled inter-event times against Exp(1)."""
    path = _ensure(path)
    theo, emp = qq_points(deltas)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(theo, emp, ".", ms=3)
    lim = max(theo.max(), emp.max())
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("Exp(1) theoretical quantiles")
    ax.set_ylabel("rescaled inter-event times")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_bias_curve(df: pd.DataFrame, path: str | Path) -> Path:
    """Finite-sample bias of n_hat against window length."""
    path = _ensure(path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(df["T"], df["mean_n_hat"], yerr=df["sd_n_hat"],
                marker="o", capsize=3, label=r"mean $\hat n$ $\pm$ sd")
    ax.axhline(float(df["true_n"].iloc[0]), color="k", ls="--", lw=1,
               label=f"true n = {df['true_n'].iloc[0]:g}")
    ax.set_xscale("log")
    ax.set_xlabel("window length T (log scale)")
    ax.set_ylabel(r"$\hat n$")
    ax.set_title("Finite-sample bias of the branching-ratio estimate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
