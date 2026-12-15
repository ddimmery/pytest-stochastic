"""Budget split: give the sequential stage 99% of failure_prob instead of 50%.

The fixed-n fallback then gets 1% (n_max grows by ~ln(100)/ln(2e8) ~ 25%,
which only matters for tests that reach the cap).  Effect on failing runs
(broken variants), framework e-process and the Cantelli design.

    uv run python research/efficiency/limits/splits.py
"""

from __future__ import annotations

import numpy as np
from lib import FRAMEWORK, Design, load_pools, make_plan, simulate
from problems import PROBLEMS

FWC = Design("framework+cantelli", w_cantelli=1.0, cantelli_mult=(1.0,))


def main():
    pools = load_pools()
    print(f"{'problem':16} {'decl':6} {'design':12} {'alpha/2':>8} {'0.99 alpha':>10}")
    for name, prob in PROBLEMS.items():
        sd = float(pools[f"{name}/sd40"])
        for decl, extra in (("bounds", {}), ("var", {"variance": (2 * sd) ** 2})):
            plan = make_plan(prob.claim, **extra)
            a = prob.claim["failure_prob"]
            for dn, d in (("framework", FRAMEWORK), ("fw+cantelli", FWC)):
                if decl == "bounds" and dn != "framework":
                    continue
                pool = pools[f"{name}/broken"]
                n1, _ = simulate(pool, plan, d, trials=100, seed=1)
                n2, _ = simulate(pool, plan, d, trials=100, seed=1, alpha=0.99 * a)
                print(
                    f"{name:16} {decl:6} {dn:12} {np.mean(n1):8.1f} {np.mean(n2):10.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
