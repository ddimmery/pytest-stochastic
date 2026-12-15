"""Floors on the number of full replicates, against what the framework uses.

For each shared problem and declaration:

* ``pt``   -- point-mass floor: the fewest replicates *any* valid test needs
  when every replicate equals the pool mean x (``p_star`` / ``floor_n``),
  ceil'ed; for the framework's (edge-adjusted) hypotheses, and in brackets
  for the hypotheses as claimed where they differ;
* ``info`` -- information floor ln(1/level) / KL_inf(P, null) for the
  empirical law P of 1000 replicates: a lower bound on E[replicates] of any
  test that passes (fails) with probability ~1 (Kaufmann et al. 2016,
  Lemma 1 with KL_inf from Honda & Takemura 2010 and its moment analogue);
* ``fw@x`` -- replicates the framework uses on the constant sequence x, x, ...;
* ``fw``   -- the framework's mean on bootstrap sequences from the pool.

    uv run python research/efficiency/limits/floors.py
"""

from __future__ import annotations

import math

import numpy as np
from lib import (
    FRAMEWORK,
    _oriented_support,
    decide,
    kl_inf_bounds,
    kl_inf_variance,
    load_pools,
    make_plan,
    point_floors,
    simulate,
)
from problems import PROBLEMS

from pytest_stochastic.bounds import second_moment_bound
from pytest_stochastic.sequential import bad_regions, ok_nulls


def info_floor(pool, plan, verdict):
    cfg, props = plan.config, plan.properties
    var = second_moment_bound(props)
    bounds = props.get("bounds")
    if verdict == "pass":
        hyps, level = bad_regions(cfg), cfg.miss_prob
    else:
        hyps, level = ok_nulls(cfg), cfg.failure_prob
    vals = []
    for m, s in hyps:
        y = s * (pool - m)
        lo, hi = _oriented_support(m, s, bounds)
        if var is None:
            k = kl_inf_bounds(y, lo)
        else:
            k = kl_inf_variance(y, var, (lo, hi))
        vals.append(math.log(1 / level) / k if k > 0 else math.inf)
    # pass: every region must be rejected; fail: the facing one suffices
    return max(vals) if verdict == "pass" else min(vals)


def const_run(plan, x):
    v, n = decide(np.full(5000, x), plan, FRAMEWORK)
    return n if v else math.inf


def main():
    pools = load_pools()
    print(
        f"{'problem':16} {'decl':6} {'variant':8} {'x':>8} {'pt':>9} {'info':>7} "
        f"{'fw@x':>5} {'fw':>6}"
    )
    for name, prob in PROBLEMS.items():
        sd = float(pools[f"{name}/sd40"])
        for decl, extra in (
            ("bounds", {}),
            ("var", {"variance": (2 * sd) ** 2}),
            ("subG", {"sub_gaussian_param": 2 * sd}),
        ):
            plan = make_plan(prob.claim, **extra)
            for variant, verdict in (("healthy", "pass"), ("broken", "fail")):
                pool = pools[f"{name}/{variant}"]
                x = float(pool.mean())
                eff = point_floors(plan.config, plan.properties, x, effective=True)
                cla = point_floors(plan.config, plan.properties, x, effective=False)
                k = 0 if verdict == "pass" else 1
                pt = f"{math.ceil(eff[k])}" + (
                    "" if math.ceil(cla[k]) == math.ceil(eff[k]) else f" ({math.ceil(cla[k])})"
                )
                info = info_floor(pool, plan, verdict) if decl != "subG" else float("nan")
                ns, _ = simulate(pool, plan, FRAMEWORK, trials=100, seed=1)
                print(
                    f"{name:16} {decl:6} {variant:8} {x:8.4f} {pt:>9} {info:7.1f} "
                    f"{const_run(plan, x):>5} {ns.mean():6.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
