"""Validity evidence for the new e-process components.

1. Exact one-step checks, E[exp g] <= 1 under the null, for every
   component and for the full mixtures, over random discrete laws that
   satisfy the declarations (as in tests/test_sequential.py).
2. Worst case by linear programming: for the Cantelli factor
   f(y) = ((y + u)_+)^2 / (var + u^2), sup E_Q f over *all* laws on a fine
   grid with mean mu <= 0 and variance <= var (``scipy.optimize.linprog``).
3. Exact multi-step check of the predictable GRAPA bet by enumerating all
   paths of length 5 under three-point laws with mean on the null boundary.
4. End-to-end error rates by seeded simulation at budgets large enough to
   measure (miss_prob = failure_prob = 0.1), under the extremal laws.

    uv run python research/efficiency/limits/validity.py     # ~3 min
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from lib import FRAMEWORK, Design, make_plan, simulate
from scipy.optimize import linprog

EXP = Design(
    "expensive",
    w_bet=0.01,
    w_grapa=0.09,
    w_catoni=0.1,
    w_cantelli=0.8,
    cantelli_mult=(1.0, 2.0, 4.0),
    w_subg=0.8,
)
GRAPA = Design("grapa", w_bet=0.0, w_grapa=1.0)
FWC = Design("framework+cantelli", w_cantelli=1.0, cantelli_mult=(1.0,))


def one_step(design, m, sign, gap, props, support, probs):
    vals = [math.exp(design(m, sign, gap, props).update(np.array([x]))[0]) for x in support]
    return float(np.dot(probs, vals))


def check_one_step(rng, n_laws=400):
    worst = 0.0
    for _ in range(n_laws):
        k = rng.integers(2, 6)
        support = rng.uniform(0, 1, k)
        probs = rng.dirichlet(np.full(k, rng.choice([0.2, 1.0, 5.0])))
        mean = probs @ support
        var = probs @ (support - mean) ** 2
        sign = rng.choice([1, -1])
        m = mean + sign * rng.choice([0.0, rng.uniform(0, 0.2)])  # null holds
        props = {"bounds": (0.0, 1.0), "variance": var * rng.choice([1.0, 1.5])}
        if rng.random() < 0.3:
            props["sub_gaussian_param"] = 0.5  # every law on [0, 1] is 1/2-sub-G
        gap = rng.uniform(0.01, 0.3)
        for design in (EXP, GRAPA, FWC):
            worst = max(worst, one_step(design, m, sign, gap, props, support, probs))
    return worst


def cantelli_lp(var, u, lo=-20.0, hi=20.0, grid=8001):
    """sup E_Q ((y+u)_+)^2/(var+u^2) over laws on a grid, E y = mu, Var <= var,
    maximised over a range of mu <= 0."""
    z = np.linspace(lo, hi, grid)
    f = np.maximum(z + u, 0.0) ** 2 / (var + u * u)
    best = 0.0
    for mu in np.concatenate([[0.0], -np.geomspace(1e-3, 5, 12) * math.sqrt(var)]):
        a_eq = np.vstack([np.ones_like(z), z])
        b_eq = np.array([1.0, mu])
        a_ub = ((z - mu) ** 2)[None, :]
        res = linprog(
            -f, A_ub=a_ub, b_ub=[var], A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs"
        )
        best = max(best, -res.fun)
    return best


def grapa_enumeration(rng, n_laws=30, steps=5):
    worst = 0.0
    for _ in range(n_laws):
        support = np.sort(rng.uniform(0, 1, 3))
        probs = rng.dirichlet(np.ones(3))
        m = float(probs @ support)  # null boundary: a martingale, E = 1 exactly
        for sign in (1, -1):
            total = 0.0
            for path in itertools.product(range(3), repeat=steps):
                p = np.prod(probs[list(path)])
                le = GRAPA(m, sign, 0.05, {"bounds": (0.0, 1.0)}).update(support[list(path)])
                total += p * math.exp(le[-1])
            worst = max(worst, total)
    return worst


def end_to_end(trials=2000):
    """False-pass / false-fail rates at budget 0.1 under extremal laws."""
    rows = []
    claim = dict(
        expected=0.90,
        atol=0.03,
        bounds=(0.0, 1.0),
        side="greater",
        failure_prob=0.1,
        miss_prob=0.1,
    )
    sd = 0.016
    for decl, extra in (("bounds", {}), ("var", {"variance": (2 * sd) ** 2})):
        plan = make_plan(claim, **extra)
        m_bad = 0.84  # BAD boundary (no edge adjustment applies here)
        for x in (0.9, 0.948, 0.99):
            # extremal BAD law: mass p on x, the rest on z, mean exactly m_bad
            d = x - m_bad
            p = m_bad / x
            if "variance" in extra:
                p = min(p, extra["variance"] / (extra["variance"] + d * d))
            z = m_bad - p * d / (1 - p)

            def draw(r, n, x=x, z=z, p=p):
                return np.where(r.random(n) < p, x, z)

            for dn, design in (
                ("framework", None),
                ("grapa", GRAPA),
                ("fw+cantelli", FWC),
                ("expensive", EXP),
            ):
                ns, ps = simulate(
                    None, plan, design or FRAMEWORK, trials=trials, seed=11, draw=draw
                )
                rows.append(
                    (decl, "false pass", f"{{{x}: {p:.3f}, {z:.3f}}}", dn, ps.mean(), ns.mean())
                )
        # extremal OK law for a false fail: mass on x < 0.9 and on a high point
        mu0 = 0.9
        for x in (0.8, 0.85, 0.87):
            d = mu0 - x
            p = (1.0 - mu0) / (1.0 - x)
            if "variance" in extra:
                p = min(p, extra["variance"] / (extra["variance"] + d * d))
            z = mu0 + p * d / (1 - p)

            def draw(r, n, x=x, z=z, p=p):
                return np.where(r.random(n) < p, x, z)

            for dn, design in (
                ("framework", None),
                ("grapa", GRAPA),
                ("fw+cantelli", FWC),
                ("expensive", EXP),
            ):
                ns, ps = simulate(
                    None, plan, design or FRAMEWORK, trials=trials, seed=12, draw=draw
                )
                rows.append(
                    (
                        decl,
                        "false fail",
                        f"{{{x}: {p:.3f}, {z:.3f}}}",
                        dn,
                        1 - ps.mean(),
                        ns.mean(),
                    )
                )
    return rows


def main():
    rng = np.random.default_rng(0)
    print(f"1. max one-step E[exp g] over 400 random laws (mixtures): {check_one_step(rng):.12f}")
    worst = max(cantelli_lp(v, v / g) for v in (0.1, 1.0) for g in (0.1, 0.5, 1.0, 3.0))
    print(f"2. LP worst case of the Cantelli factor over all laws: {worst:.9f}")
    print(
        f"3. max E[E_5] of GRAPA over 30 three-point laws x 2 signs: {grapa_enumeration(rng):.12f}"
    )
    print("4. end-to-end at miss_prob = failure_prob = 0.1 (2000 seeds; s.e. <= 0.007)")
    for decl, kind, law, dn, rate, n in end_to_end():
        print(
            f"   {decl:6} {kind:10} law {law:28} {dn:10} rate {rate:.4f}  mean n {n:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
