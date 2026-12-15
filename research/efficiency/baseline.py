"""Baseline: what the current framework spends on each shared problem.

For every problem and variant, runs the unmodified ``run_test`` (early
stopping on) with bounds only, and with a declared variance of 4x the
observed run-to-run variance where that is the natural declaration, and
reports replicates used and work units (procedure steps) spent.

    uv run python research/efficiency/baseline.py [--trials 20]
"""

from __future__ import annotations

import argparse

import numpy as np
from problems import PROBLEMS

from pytest_stochastic.runtime import run_test
from pytest_stochastic.selection import build_plan
from pytest_stochastic.validation import validate_and_build_config


def plan_for(claim, **extra):
    c = dict(claim)
    c.update(extra)
    config = validate_and_build_config(
        expected=c["expected"],
        atol=c["atol"],
        rtol=0.0,
        failure_prob=c["failure_prob"],
        miss_prob=c["miss_prob"],
        bounds=c.get("bounds"),
        variance=c.get("variance"),
        sub_gaussian_param=None,
        symmetric=False,
        moment_bound=None,
        side=c["side"],
    )
    return build_plan(config, dict(config.declared_properties))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    print(
        f"{'problem':18} {'variant':8} {'declaration':16} {'n_max':>7} {'pass%':>6} "
        f"{'runs (mean)':>11} {'runs (max)':>10} {'cost/run':>8}"
    )
    for name, prob in PROBLEMS.items():
        # run-to-run s.d. of the final statistic (healthy), for the variance declaration
        r = np.random.default_rng(0)
        sd = np.std([prob.sample(r) for _ in range(40)])
        for decl, extra in (("bounds", {}), ("var=(2sd)^2", {"variance": (2 * sd) ** 2})):
            plan = plan_for(prob.claim, **extra)
            for variant in ("healthy", "broken"):
                ns, passes = [], 0
                for t in range(args.trials):
                    res = run_test(lambda rng, v=variant: prob.sample(rng, v), plan, seed=1000 + t)
                    ns.append(res.n)
                    passes += res.passed
                cost = prob.run(np.random.default_rng(0)).cost
                print(
                    f"{name:18} {variant:8} {decl:16} {plan.n_max:7d} {100 * passes / args.trials:6.0f} "
                    f"{np.mean(ns):11.1f} {np.max(ns):10d} {cost:8.0f}"
                )


if __name__ == "__main__":
    main()
