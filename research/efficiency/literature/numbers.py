"""Back-of-envelope numbers for the literature survey (no simulation; closed forms only).

Run: uv run python research/efficiency/literature/numbers.py
"""

import math

# Correlations of checkpoint metric with final metric, measured on 60 healthy runs of problems.py
# (moons_mlp, 60 healthy runs): step -> rho, horizon 300.
MOONS = {10: 0.05, 20: 0.19, 40: 0.37, 75: 0.54, 150: 0.82}
HORIZON = 300


def mfmc_ratio(rho: float, w: float) -> float:
    """Peherstorfer et al. (2016) eq. (3.15), k=1: MSE(MFMC)/MSE(MC) at equal
    cost, low-fidelity cost w (relative to high-fidelity cost 1), separate draws.
    Values > 1 mean MFMC loses to plain MC (one would then not use the proxy)."""
    return (math.sqrt(1 - rho**2) + math.sqrt(w * rho**2)) ** 2


def nested_ratio(rho: float, w: float) -> float:
    """Same, but the full run's prefix *is* the truncated run (nested costs):
    n full runs, N >= n truncated prefixes, cost n(1-w) + N w, optimal CV
    coefficient. Var*cost minimised by Cauchy-Schwarz (derived here, not from
    a source): (sqrt((1-rho^2)(1-w)) + rho sqrt(w))^2, attained at
    n/N = sqrt(w (1-rho^2) / ((1-w) rho^2)); when that exceeds 1 (w > rho^2)
    the constraint N >= n binds and the best design is plain MC (ratio 1)."""
    if w >= rho**2:
        return 1.0
    return (math.sqrt((1 - rho**2) * (1 - w)) + rho * math.sqrt(w)) ** 2


print("Two-fidelity control variates on moons_mlp (cost-normalised variance; <1 is a gain)")
print(f"{'step':>5} {'w':>6} {'rho':>5} {'MFMC':>7} {'nested':>7} {'max gain if proxy free':>22}")
for step, rho in MOONS.items():
    w = step / HORIZON
    print(
        f"{step:>5} {w:>6.3f} {rho:>5.2f} {mfmc_ratio(rho, w):>7.3f} "
        f"{nested_ratio(rho, w):>7.3f} {1 / (1 - rho**2):>22.2f}"
    )

print("\nCorrelation needed for a 10x / 100x gain with a free proxy (w -> 0): rho >=")
for gain in (10, 100):
    print(f"  {gain}x: rho = {math.sqrt(1 - 1 / gain):.4f}")

print("\nBounds-only floor on FULL replicates for a pass (every replicate scores x,")
print("BAD boundary m): ln(1/beta)/ln(x/m)")
for beta in (1e-3, 1e-2, 0.05, 0.1):
    print(
        f"  beta={beta:<6} moons x=0.95, m=0.84: {math.log(1 / beta) / math.log(0.95 / 0.84):6.1f}"
    )

print("\nQuantile reformulation: claim P(Y >= t) high; BAD = P(Y >= t) <= q_bad.")
print("Floor when every replicate clears t: ln(1/beta)/ln(1/q_bad)")
for q_bad in (0.5, 0.8, 0.9):
    row = "  ".join(
        f"beta={b}: {math.log(1 / b) / math.log(1 / q_bad):5.1f}" for b in (1e-2, 1e-3)
    )
    print(f"  q_bad={q_bad}: {row}")

print("\nKnown-variance (sub-Gaussian) idealised count 2 sigma^2 ln(1/beta) / gap^2,")
print("moons gap = 0.95 - 0.84 = 0.11, beta = 1e-2:")
for sd in (0.05, 0.016):
    print(f"  sigma={sd}: {2 * sd**2 * math.log(100) / 0.11**2:.2f}")

print("\nMani et al. (2025) Gaussian threshold for PPI++ to help: rho >= 1/sqrt(n-2)")
for n in (6, 10, 20, 40):
    print(f"  n={n}: rho >= {1 / math.sqrt(n - 2):.3f}")

print("\nParallel wall time: K workers, stopping at tau runs (processed in seed order)")
for tau in (6, 44):
    print(
        "  tau=%d: " % tau
        + "  ".join(
            f"K={k}: {math.ceil(tau / k)} rounds, <= {k - 1} wasted" for k in (1, 4, 16, 64)
        )
    )
