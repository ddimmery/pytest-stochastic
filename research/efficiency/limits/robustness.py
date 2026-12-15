"""Do the small-n designs cost anything where samples are cheap and noisy?

Runs the framework and the candidate designs on the scenarios of
``benchmarks/sample_counts.py`` (true claims: passing runs) and on the same
scenarios moved into BAD, mean at expected - 2.5 tol (failing runs), plus a
"crashes" scenario: training-run accuracy where 2% of runs crash to
accuracy 0 (mean still 0.93 >= 0.90).  failure_prob = 1e-8, miss_prob =
1e-3 (the default).  Mean samples used over 60 seeds; a trailing * marks a
wrong verdict rate above 0.

    uv run python research/efficiency/limits/robustness.py     # ~15 min
"""

from __future__ import annotations

import math

import numpy as np
from lib import FRAMEWORK, Design, make_plan, simulate

OLS = (-2.4554, 6.4554)


def clipped_normal(mu, sd, lo, hi):
    return lambda r, n: np.clip(r.normal(mu, sd, n), lo, hi)


def crashes(r, n):
    x = np.clip(r.normal(0.948, 0.016, n), 0, 1)
    return np.where(r.random(n) < 0.02, 0.0, x)


BASE = dict(failure_prob=1e-8, miss_prob=1e-3, side="two-sided")
# (name, claim, healthy draw, shift direction for the failing version: the
# failing draw is the healthy one moved by -2.5 tol * dir, clipped to bounds)
SCEN = [
    ("Uniform(0,1)", dict(expected=0.5, atol=0.05, bounds=(0, 1)), lambda r, n: r.random(n)),
    (
        "Bernoulli(0.5)",
        dict(expected=0.5, atol=0.05, bounds=(0, 1)),
        lambda r, n: (r.random(n) < 0.5).astype(float),
    ),
    (
        "low-noise sd 0.02",
        dict(expected=0.5, atol=0.05, bounds=(0, 1)),
        clipped_normal(0.5, 0.02, 0, 1),
    ),
    (
        "Bernoulli(0.96)>=0.9",
        dict(expected=0.9, atol=0.03, bounds=(0, 1), side="greater"),
        lambda r, n: (r.random(n) < 0.96).astype(float),
    ),
    (
        "train acc .948+-.016",
        dict(expected=0.9, atol=0.03, bounds=(0, 1), side="greater"),
        clipped_normal(0.948, 0.016, 0, 1),
    ),
    (
        "  + var .05^2",
        dict(expected=0.9, atol=0.03, bounds=(0, 1), side="greater", variance=0.05**2),
        clipped_normal(0.948, 0.016, 0, 1),
    ),
    ("  2% crash to 0", dict(expected=0.9, atol=0.03, bounds=(0, 1), side="greater"), crashes),
    ("OLS bounds", dict(expected=2.0, atol=0.1, bounds=OLS), clipped_normal(2.0, 0.1692, *OLS)),
    (
        "OLS bounds+var",
        dict(expected=2.0, atol=0.1, bounds=OLS, variance=0.0287),
        clipped_normal(2.0, 0.1692, *OLS),
    ),
    (
        "N(0,1) var 1",
        dict(expected=0.0, atol=0.1, variance=1.0),
        lambda r, n: r.standard_normal(n),
    ),
    (
        "t3 var 1",
        dict(expected=0.0, atol=0.1, variance=1.0),
        lambda r, n: r.standard_t(3, n) / math.sqrt(3),
    ),
    (
        "N(0,1) subG 1",
        dict(expected=0.0, atol=0.1, sub_gaussian_param=1.0),
        lambda r, n: r.standard_normal(n),
    ),
]

DESIGNS = {
    "framework": FRAMEWORK,
    "cap-0.9": Design("cap-0.9", cap_weight=0.9),
    "grapa": Design("grapa", w_bet=0.0, w_grapa=1.0),
    "grapa-mix": Design("grapa-mix", w_bet=0.1, w_grapa=0.9),
    "framework+cantelli": Design("framework+cantelli", w_cantelli=1.0, cantelli_mult=(1.0,)),
    "expensive": Design(
        "expensive",
        w_bet=0.01,
        w_grapa=0.09,
        w_catoni=0.1,
        w_cantelli=0.8,
        cantelli_mult=(1.0,),
        w_subg=0.8,
    ),
}


def shifted(draw, claim):
    """The healthy draw moved so that its mean sits at expected - 2.5 tol
    (inside BAD), then clipped to the bounds.  Clipping can move the mean
    back: Bernoulli(0.5) ends up at 0.4375, inside the indifference zone,
    so its "fail" row has mixed verdicts by design."""
    lo, hi = claim.get("bounds", (-math.inf, math.inf))
    mean = float(np.mean(draw(np.random.default_rng(0), 400_000)))
    sh = claim["expected"] - 2.5 * claim["atol"] - mean
    return lambda r, n: np.clip(draw(r, n) + sh, lo, hi)


def main(trials=60):
    print(f"{'scenario':22} {'verdict':7} " + " ".join(f"{d:>11}" for d in DESIGNS))
    for name, claim, draw in SCEN:
        plan = make_plan({**BASE, **claim})
        for verdict, dr in (("pass", draw), ("fail", shifted(draw, claim))):
            cells = []
            for d in DESIGNS.values():
                ns, ps = simulate(None, plan, d, trials=trials, seed=2, draw=dr)
                wrong = (1 - ps.mean()) if verdict == "pass" else ps.mean()
                cells.append(f"{ns.mean():8.1f}" + ("*  " if wrong > 0 else "   "))
            print(f"{name:22} {verdict:7} " + " ".join(f"{c:>11}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
