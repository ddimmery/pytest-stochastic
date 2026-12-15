"""Declaring bounds tighter than the statistic's true range is not rescued
by the run-time bounds check.

linreg_sgd, claim E[dist] <= 0.02 +- 0.01 (BAD: mean >= 0.04).  A BAD
procedure: with probability r a run diverges (dist = 1.0, the true upper
bound), otherwise it is healthy (bootstrap from the healthy pool); r =
0.037 puts the mean at 0.040.  The test declares bounds=(0, 0.1) without
clipping, so a diverged run raises PropertyViolationError -- but only if one
is drawn before the test passes.  Real ``run_test``, 2000 seeds.

    uv run python research/efficiency/limits/tight_bounds.py
"""

from __future__ import annotations

import numpy as np
from lib import load_pools, make_plan
from problems import PROBLEMS

from pytest_stochastic.runtime import run_test
from pytest_stochastic.types import PropertyViolationError


def main(trials=2000):
    pool = load_pools()["linreg_sgd/healthy"]
    claim = dict(PROBLEMS["linreg_sgd"].claim)
    for r in (0.037, 0.1, 0.2):

        def sample(rng, r=r):
            return 1.0 if rng.random() < r else float(rng.choice(pool))

        mean = (1 - r) * pool.mean() + r
        for bounds in ((0.0, 1.0), (0.0, 0.1)):
            plan = make_plan(claim, bounds=bounds)
            passes = errors = 0
            ns = []
            for seed in range(trials):
                try:
                    res = run_test(sample, plan, seed=seed)
                    passes += res.passed
                    ns.append(res.n)
                except PropertyViolationError:
                    errors += 1
            print(
                f"r={r:5.3f} mean={mean:.4f} declared bounds={bounds}: "
                f"P(pass)={passes / trials:.3f} (miss_prob {claim['miss_prob']}), "
                f"P(bounds error)={errors / trials:.3f}, "
                f"mean n when no error={np.mean(ns) if ns else float('nan'):.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
