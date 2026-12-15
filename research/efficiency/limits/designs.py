"""Replicates used by candidate e-process designs on the shared problems.

Every design keeps the framework's stopping rule, hypotheses and budgets
(``lib.decide`` mirrors ``SequentialTest``); only the one-sided e-process
changes.  Sequences are bootstrap draws from the 1000-run pools
(``pools.py``); 200 sequences per cell, seed 1.

    uv run python research/efficiency/limits/designs.py      # ~3 min
"""

from __future__ import annotations

import math

import numpy as np
from lib import FRAMEWORK, Design, load_pools, make_plan, point_floors, simulate
from problems import PROBLEMS

DESIGNS = {
    "framework": FRAMEWORK,
    # bounds: all betting weight on the cap bet / 90% on it / predictable plug-in
    "cap-only": Design("cap-only", bet_grid="cap"),
    "cap-0.9": Design("cap-0.9", cap_weight=0.9),
    "plug-in": Design("plug-in", w_bet=0.0, w_plugin=1.0),
    # variance / sub-Gaussian: add a Cantelli family and lean on it
    "cantelli": Design("cantelli", w_bet=0.1, cap_weight=0.9, w_catoni=0.1,
                       w_cantelli=0.8, cantelli_mult=(1.0,), w_subg=0.8),
    # the proposed default for expensive tests: plug-in bet, Cantelli, sub-G
    "expensive": Design("expensive", w_bet=0.0, w_plugin=0.1, w_catoni=0.1,
                        w_cantelli=0.8, cantelli_mult=(1.0,), w_subg=0.8),
}


def main(trials=200):
    pools = load_pools()
    names = list(DESIGNS)
    print(f"{'problem':16} {'decl':6} {'variant':8} {'floor':>5} " +
          " ".join(f"{n:>10}" for n in names))
    for name, prob in PROBLEMS.items():
        sd = float(pools[f"{name}/sd40"])
        for decl, extra in (("bounds", {}), ("var", {"variance": (2 * sd) ** 2}),
                            ("subG", {"sub_gaussian_param": 2 * sd})):
            plan = make_plan(prob.claim, **extra)
            for variant in ("healthy", "broken"):
                pool = pools[f"{name}/{variant}"]
                fl = point_floors(plan.config, plan.properties, float(pool.mean()))
                fl = math.ceil(fl[0] if variant == "healthy" else fl[1])
                cells = []
                for dn in names:
                    ns, ps = simulate(pool, plan, DESIGNS[dn], trials=trials, seed=1)
                    ok = ps.mean() if variant == "healthy" else 1 - ps.mean()
                    cells.append(f"{ns.mean():6.1f}" + ("   " if ok == 1 else f"*{ok:.0%}"[:4]))
                print(f"{name:16} {decl:6} {variant:8} {fl:5d} " +
                      " ".join(f"{c:>10}" for c in cells), flush=True)
    print("(* = share of correct verdicts when below 100%)")


if __name__ == "__main__":
    main()
