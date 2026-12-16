"""Stacking levers that do not depend on the test function.

Every lever here works the same way whatever the function under test is: it
uses only the claim, the declarations and the stream of run outcomes. The
script measures, cumulatively, how many full runs a test needs:

  A0  today's framework (bounds only, miss_prob = 0.01)
  A1  + a prior that puts 90% of the betting weight on the largest bet, and
        a Cantelli family whenever a variance is declared        [same claim]
  B   + miss_prob = 0.1 per CI run, with a fresh seed every run   [policy]
  C   + clip the statistic at 10 tolerances beyond expected       [claim]
  D   + a declared (tuned) variance, (2 sd)^2                     [trusted]

on the three shared problems (bootstrap from ``limits/pools.npz``) and on a
generic battery of outcome distributions, so the factors can be seen not to
hinge on any one function. Run from the repo root:

    uv run python research/efficiency/stack/stack.py [--trials 100]   # ~3 min
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "limits"))
sys.path.insert(0, str(HERE.parent))

from lib import FRAMEWORK, Design, load_pools, make_plan, simulate  # noqa: E402
from problems import PROBLEMS  # noqa: E402

STACK = Design("stack", cap_weight=0.9, w_cantelli=1.0, cantelli_mult=(1.0,))
CLIP_TOLS = 10.0


def clip_spec(claim):
    """Bounds of the statistic clipped at CLIP_TOLS tolerances beyond expected."""
    a, b = claim["bounds"]
    e, k = claim["expected"], CLIP_TOLS * claim["atol"]
    lo = max(a, e - k) if claim["side"] in ("greater", "two-sided") else a
    hi = min(b, e + k) if claim["side"] in ("less", "two-sided") else b
    return lo, hi


def catastrophe_rate(claim, x, bounds):
    """Smallest rate of runs at the worst clipped value that a pass rules out.

    A run distribution that is at x except for a fraction r of runs at the
    worst end of ``bounds`` has mean in BAD iff r >= this value."""
    e, tol = claim["expected"], claim["atol"]
    rates = []
    if claim["side"] in ("greater", "two-sided"):
        m, worst = e - 2 * tol, bounds[0]
        rates.append((x - m) / (x - worst))
    if claim["side"] in ("less", "two-sided"):
        m, worst = e + 2 * tol, bounds[1]
        rates.append((m - x) / (worst - x))
    return min(rates)


def configs(claim, sd):
    lo, hi = clip_spec(claim)
    var = (2 * sd) ** 2
    return [
        ("A0 framework", FRAMEWORK, dict(miss_prob=1e-2), None),
        ("A1 +prior/Cantelli", STACK, dict(miss_prob=1e-2), None),
        ("B  +miss 0.1/CI run", STACK, dict(miss_prob=0.1), None),
        ("C  +clip 10 tol", STACK, dict(miss_prob=0.1, bounds=(lo, hi)), (lo, hi)),
        (
            "D  +tuned variance",
            STACK,
            dict(miss_prob=0.1, bounds=(lo, hi), variance=var),
            (lo, hi),
        ),
        ("D' variance, no clip", STACK, dict(miss_prob=0.1, variance=var), None),
    ]


def run_case(label, claim, draw_healthy, draw_broken, sd, x_healthy, trials, seed):
    rows = []
    base = None
    for name, design, extra, clip in configs(claim, sd):
        plan = make_plan(claim, **extra)
        out = {}
        for variant, draw in (("healthy", draw_healthy), ("broken", draw_broken)):
            if draw is None:
                continue
            d = draw if clip is None else (lambda r, n, f=draw, c=clip: np.clip(f(r, n), *c))
            ns, passed = simulate(None, plan, design, trials=trials, seed=seed, draw=d)
            out[variant] = (ns.mean(), passed.mean())
        bounds = clip if clip is not None else claim["bounds"]
        r = catastrophe_rate(claim, x_healthy, bounds)
        if base is None:
            base = out["healthy"][0]
        rows.append((name, out, base / out["healthy"][0], r))
    print(f"\n{label}")
    print(
        f"  {'config':22} {'healthy runs':>12} {'x less':>7} {'pass%':>6} "
        f"{'broken runs':>12} {'pass%':>6} {'catches r>=':>11}"
    )
    for name, out, factor, r in rows:
        h = out["healthy"]
        b = out.get("broken")
        bs = f"{b[0]:12.1f} {100 * b[1]:6.0f}" if b else f"{'':12} {'':6}"
        print(f"  {name:22} {h[0]:12.1f} {factor:7.1f} {100 * h[1]:6.0f} {bs} {r:11.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    args = ap.parse_args()
    pools = load_pools()
    for name, prob in PROBLEMS.items():
        h, b = pools[f"{name}/healthy"], pools[f"{name}/broken"]
        run_case(
            f"{name}  (claim {prob.claim['side']} {prob.claim['expected']} +/- "
            f"{prob.claim['atol']}, bounds {prob.claim['bounds']})",
            prob.claim,
            lambda r, n, p=h: r.choice(p, size=n),
            lambda r, n, p=b: r.choice(p, size=n),
            float(pools[f"{name}/sd40"]),
            float(h.mean()),
            args.trials,
            1,
        )

    # Generic battery: run outcomes on [0, 1] against "E >= 0.90, atol 0.03".
    claim = dict(
        expected=0.90,
        atol=0.03,
        bounds=(0.0, 1.0),
        side="greater",
        failure_prob=1e-8,
        miss_prob=1e-2,
    )
    print(
        "\nGeneric battery: Beta(mean, sd) outcomes, claim E >= 0.90 +/- 0.03; broken = mean 0.80"
    )
    summary = []
    for mean in (0.93, 0.95, 0.97):
        for sd in (0.005, 0.02, 0.04):

            def beta(r, n, m=mean, s=sd):
                k = m * (1 - m) / s**2 - 1
                return r.beta(m * k, (1 - m) * k, size=n)

            def broken(r, n, s=sd):
                k = 0.8 * 0.2 / s**2 - 1
                return r.beta(0.8 * k, 0.2 * k, size=n)

            rows = run_case(
                f"Beta mean {mean} sd {sd}", claim, beta, broken, sd, mean, args.trials, 2
            )
            summary.append([f for _, _, f, _ in rows])
    for p in (0.95, 0.99):
        rows = run_case(
            f"Bernoulli({p}) (each run succeeds or collapses)",
            claim,
            lambda r, n, q=p: (r.uniform(size=n) < q).astype(float),
            lambda r, n: (r.uniform(size=n) < 0.8).astype(float),
            math.sqrt(p * (1 - p)),
            p,
            args.trials,
            3,
        )
    s = np.array(summary)
    print("\nBeta battery, cumulative factor on healthy runs (min / median / max over 9 cases):")
    for i, (name, *_rest) in enumerate(configs(claim, 0.02)):
        print(
            f"  {name:22} {s[:, i].min():5.1f} / {np.median(s[:, i]):5.1f} / {s[:, i].max():5.1f}"
        )


if __name__ == "__main__":
    main()
