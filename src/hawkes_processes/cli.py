"""Command line interface: simulate, fit, gof, the experiment, and the demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .events import exceedance_times, synthetic_returns
from .experiment import finite_sample, takeaway_table
from .fit import fit
from .gof import gof, rescaled_times
from .plots import plot_bias_curve, plot_intensity, plot_qq
from .simulate import expected_count, simulate_thinning

FOOTER = "Educational tooling only — not investment advice. Synthetic data."


def _load_times(path: str) -> np.ndarray:
    df = pd.read_csv(path)
    col = "time" if "time" in df.columns else df.columns[0]
    times = np.sort(df[col].to_numpy(dtype=float))
    if times.size and times[0] < 0:
        raise ValueError("event times must be non-negative")
    return times


def cmd_simulate(args: argparse.Namespace) -> int:
    times = simulate_thinning(args.mu, args.alpha, args.beta, args.T, seed=args.seed)
    n = args.alpha / args.beta
    print(f"simulated {times.size} events on [0, {args.T:g}]  "
          f"(branching ratio n = {n:.3f}, stationary expectation "
          f"{expected_count(args.mu, args.alpha, args.beta, args.T):.0f})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"time": times}).to_csv(args.out, index=False)
        print(f"written to {args.out}")
    if args.plot:
        p = plot_intensity(times, args.mu, args.alpha, args.beta, args.T,
                           f"{args.reports_dir}/intensity.png")
        print(f"chart written to {p}")
    print()
    print(FOOTER)
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    times = _load_times(args.events)
    T = args.T if args.T is not None else float(times.max() * 1.001)
    f = fit(times, T)
    print(f.summary())
    g = gof(times, f.mu, f.alpha, f.beta)
    print(g.summary())
    p = plot_qq(g.deltas, f"{args.reports_dir}/qq.png",
                "Time-rescaling Q-Q vs Exp(1)")
    print(f"chart written to {p}")
    print()
    print(FOOTER)
    return 0


def cmd_gof(args: argparse.Namespace) -> int:
    times = _load_times(args.events)
    g = gof(times, args.mu, args.alpha, args.beta)
    print(g.summary())
    p = plot_qq(g.deltas, f"{args.reports_dir}/qq.png",
                "Time-rescaling Q-Q vs Exp(1)")
    print(f"chart written to {p}")
    print()
    print(FOOTER)
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    print("How to hallucinate criticality — every row has a KNOWN truth,")
    print(f"and every setup is run across {args.seeds} independent seeds.")
    print()
    table = takeaway_table(seeds=args.seeds, seed0=args.seed)
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    print()
    print("Reading: seasonality with ZERO self-excitation fits as n ~ 0.8 and")
    print("the standard diagnostics almost never object; the misspecified")
    print("kernel biases n downward and is caught only sometimes, and only by")
    print("the independence (Ljung-Box) test. The point estimate is not")
    print("evidence; out-of-model checks (deseasonalise, vary the kernel) are.")
    print()
    bias = finite_sample(seed=args.seed)
    print("Finite-sample bias — genuine Hawkes, true n = 0.8, short windows:")
    print()
    print(bias.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    p1 = plot_bias_curve(bias, f"{args.reports_dir}/bias_curve.png")
    # Q-Q for the misspecified-kernel fit, the experiment's smoking gun.
    from .events import two_exp_hawkes

    times = two_exp_hawkes(mu=0.3, n1=0.3, beta1=20.0, n2=0.4, beta2=0.02,
                           T=1500.0, seed=args.seed)
    f = fit(times, 1500.0)
    deltas = rescaled_times(times, f.mu, f.alpha, f.beta)
    p2 = plot_qq(deltas, f"{args.reports_dir}/qq_misspec.png",
                 "Misspecified kernel: only the tail betrays it")
    print(f"\ncharts written to {p1} and {p2}")
    print()
    print(FOOTER)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    returns = synthetic_returns(n=args.n, seed=args.seed)
    times, T = exceedance_times(returns, quantile=args.quantile)
    print(f"|return| exceedances of the {args.quantile:.0%} quantile: "
          f"{times.size} events over T = {T:g}")
    f = fit(times, T)
    print(f.summary())
    g = gof(times, f.mu, f.alpha, f.beta)
    print(g.summary())
    print()
    print("Framing: the generator is stochastic-vol with ZERO self-excitation;")
    print("the fitted n describes clustering, it does not prove contagion.")
    print()
    print(FOOTER)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hawkes",
        description="Univariate exponential-kernel Hawkes processes: exact "
        "simulation, O(N) MLE, time-rescaling goodness-of-fit, and a study of "
        "spurious near-criticality.",
    )
    parser.add_argument("--reports-dir", default="reports")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Ogata thinning simulation")
    p_sim.add_argument("--mu", type=float, default=0.5)
    p_sim.add_argument("--alpha", type=float, default=0.6)
    p_sim.add_argument("--beta", type=float, default=1.2)
    p_sim.add_argument("--T", type=float, default=1000.0)
    p_sim.add_argument("--seed", type=int, default=0)
    p_sim.add_argument("--out", default=None, help="write events CSV here")
    p_sim.add_argument("--plot", action="store_true")
    p_sim.add_argument("--reports-dir", default="reports")
    p_sim.set_defaults(func=cmd_simulate)

    p_fit = sub.add_parser("fit", help="MLE + goodness-of-fit on an events CSV")
    p_fit.add_argument("events", help="CSV with a 'time' column")
    p_fit.add_argument("--T", type=float, default=None,
                       help="observation window (default: just past the last event)")
    p_fit.add_argument("--reports-dir", default="reports")
    p_fit.set_defaults(func=cmd_fit)

    p_gof = sub.add_parser("gof", help="time-rescaling test for GIVEN parameters")
    p_gof.add_argument("events")
    p_gof.add_argument("--mu", type=float, required=True)
    p_gof.add_argument("--alpha", type=float, required=True)
    p_gof.add_argument("--beta", type=float, required=True)
    p_gof.add_argument("--reports-dir", default="reports")
    p_gof.set_defaults(func=cmd_gof)

    p_exp = sub.add_parser("experiment", help="how to hallucinate criticality")
    p_exp.add_argument("--seed", type=int, default=0)
    p_exp.add_argument("--seeds", type=int, default=8,
                       help="independent seeds per setup in the takeaway table")
    p_exp.add_argument("--reports-dir", default="reports")
    p_exp.set_defaults(func=cmd_experiment)

    p_demo = sub.add_parser("demo", help="exceedance events from synthetic prices")
    p_demo.add_argument("--n", type=int, default=5000)
    p_demo.add_argument("--quantile", type=float, default=0.95)
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
