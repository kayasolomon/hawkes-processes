"""Simulate, fit, verify — the full honest loop in one script.

Run from the repo root:

    python examples/quickstart.py
"""

from __future__ import annotations

from hawkes_processes import fit, gof, simulate_thinning

MU, ALPHA, BETA, T = 0.5, 0.6, 1.2, 1000.0  # true branching ratio n = 0.5

times = simulate_thinning(MU, ALPHA, BETA, T, seed=42)
print(f"simulated {times.size} events with true (mu, alpha, beta) = "
      f"({MU}, {ALPHA}, {BETA}), n = {ALPHA / BETA}")

result = fit(times, T)
print()
print(result.summary())

check = gof(times, result.mu, result.alpha, result.beta)
print(check.summary())
print()
print("A fit is not a finding until the time-rescaling test passes.")
