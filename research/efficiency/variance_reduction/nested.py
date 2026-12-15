"""Nested / conditional Monte Carlo: minimise the cheap inner noise per expensive replicate.

Moons: the statistic is accuracy on n_test fresh points given the trained
weights W.  Conditional on W it is Binomial(n_test, p(W)) / n_test, so

    Var(X_n) = Var(p(W)) + E[p(W)(1 - p(W))] / n          (outer + inner / n)

and n -> infinity is the Rao-Blackwellised statistic p(W) (same mean, as
E[X_n | W] = p(W) for every n).  The variance-limited optimum of the
evaluation size, minimising work x variance, is

    n* = sqrt(C_train * v_inner / (c_point * V_outer)).

MCMC: the Rao-Blackwellised chain average replaces each state x_t by
E[x_t | x_{t-1}, y_t] = a_t y_t + (1 - a_t) x_{t-1} (free: a_t and y_t are
computed anyway).  E[X_RB] = E[X] exactly by the tower property (the clip to
[-4, 5] is never active in 4000 replicates).

    uv run python research/efficiency/variance_reduction/nested.py [--trials 20]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from common import load_pool, plan_for, run_framework, trial_order
from vr_problems import VR

NTESTS = (100, 500, 2000, 20000, 200000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    pool = load_pool("moons_mlp")
    claim = VR["moons_mlp"].claim
    c_point = 8.0 / 2000  # eval cost per test point, in training steps (problems.py)
    print("## moons: evaluation-set size (first 400 seeds of each pool)")
    # variance declared from a 40-run healthy pilot, for both variants (as baseline.py)
    pilot_sd = {n: pool[f"healthy/alt_ntest_{n}"][:40].std(ddof=1) for n in NTESTS if n != 2000}
    pilot_sd[2000] = pool["healthy/final"][:40].std(ddof=1)
    for variant in ("healthy", "broken"):
        cols = {n: pool[f"{variant}/alt_ntest_{n}"] for n in NTESTS if n != 2000}
        cols[2000] = pool[f"{variant}/final"][:400]
        p_hat = cols[200000]
        v_inner = float(np.mean(p_hat * (1 - p_hat)))
        v_outer = float(np.var(p_hat, ddof=1) - v_inner / 200000)
        n_star = math.sqrt(300 * v_inner / (c_point * v_outer))
        print(
            f"{variant}: V_outer = {v_outer:.3g} (sd {math.sqrt(v_outer):.4f}), "
            f"v_inner = {v_inner:.3g}; inner share at n=2000: "
            f"{v_inner / 2000 / (v_outer + v_inner / 2000):.1%}; variance-limited optimum n* = {n_star:.0f}"
        )
        print(
            f"  {'n_test':>7} {'sd':>7} {'work/run':>8} {'bounds runs':>11} {'work':>8}"
            f" {'var runs':>8} {'work':>7}"
        )
        for n in sorted(cols):
            x = cols[n]
            work = 300 + 6 * c_point * n  # problems.py evaluates at 6 checkpoints
            out = []
            for plan in (plan_for(claim), plan_for(claim, variance=(2 * pilot_sd[n]) ** 2)):
                ns = [
                    run_framework(x[trial_order(400, t, 5000)], plan)[1]
                    for t in range(args.trials)
                ]
                out.append(np.mean(ns))
            print(
                f"  {n:7d} {x.std(ddof=1):7.4f} {work:8.0f} {out[0]:11.1f} {out[0] * work:8.0f}"
                f" {out[1]:8.1f} {out[1] * work:7.0f}",
                flush=True,
            )

    print("\n## metropolis: Rao-Blackwellised chain average")
    mp = load_pool("metropolis_mean")
    for variant in ("healthy", "broken"):
        x, rb = mp[f"{variant}/final"], mp[f"{variant}/alt_rb"]
        diff = rb - x
        se = diff.std(ddof=1) / math.sqrt(len(diff))
        print(
            f"{variant}: var(RB)/var(X) = {rb.var() / x.var():.3f}; "
            f"mean(RB - X) = {diff.mean():.2e} +- {se:.1e} (s.e.; 0 expected)"
        )


if __name__ == "__main__":
    main()
