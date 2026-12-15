"""Claim design: how tolerance, side, bounds and the statistic move the floor.

Prints the tables quoted in NOTES.md section 3.  Floors are point-mass
floors (``lib.point_floors``, all replicates at the healthy mean, framework
hypotheses); "fw" and "grapa" are mean replicates used on bootstrap
sequences from the pools (100 seeds), healthy (pass) / broken (fail).

    uv run python research/efficiency/limits/claims.py     # ~2 min
"""

from __future__ import annotations

import math

import numpy as np
from lib import (
    FRAMEWORK,
    Design,
    bad_regions,
    load_pools,
    make_plan,
    p_star,
    point_floors,
    simulate,
)
from problems import PROBLEMS

GRAPA = Design("grapa", w_bet=0.0, w_grapa=1.0)
EXP = Design(
    "expensive",
    w_bet=0.01,
    w_grapa=0.09,
    w_catoni=0.1,
    w_cantelli=0.8,
    cantelli_mult=(1.0,),
    w_subg=0.8,
)


def ceil(v):
    return "inf" if not math.isfinite(v) else str(math.ceil(v - 1e-9))


def catastrophe_table():
    print("A. Bounds only: replicates = clean runs needed to rule out a catastrophe rate r,")
    print("   r = (healthy - BAD boundary) / (healthy - worst value); n = ln(1/beta) / -ln(1-r)")
    rs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    print("   r          " + " ".join(f"{r:>6}" for r in rs))
    for beta in (1e-3, 1e-2, 0.05, 0.1):
        print(
            f"   beta={beta:<6}"
            + " ".join(f"{ceil(math.log(1 / beta) / -math.log(1 - r)):>6}" for r in rs)
        )
    print("   Declared variance: the BAD law's mass at x is <= var/(var+d^2) (Cantelli);")
    print("   n = ln(1/beta)/ln(1 + d^2/var).  Sub-Gaussian: n ~ 2 sigma^2 ln(1/beta)/d^2.")
    ks = [0.5, 1, 1.5, 2, 3, 4, 6, 10]
    print("   d/sigma        " + " ".join(f"{k:>5}" for k in ks))
    for beta in (1e-2, 0.1):
        print(
            f"   var  beta={beta:<5}"
            + " ".join(f"{ceil(math.log(1 / beta) / math.log(1 + k * k)):>5}" for k in ks)
        )
        print(
            f"   subG beta={beta:<5}"
            + " ".join(
                f"{ceil(math.log(1 / beta) / -math.log(p_star(k, 0.0, 1, {'sub_gaussian_param': 1.0}))):>5}"
                for k in ks
            )
        )
    print()


def moons_tolerance_table():
    print("B. moons_mlp (accuracy ~0.948, bounds (0, 1), greater): floor by claim and miss_prob")
    x = 0.9479
    print(
        f"   {'expected':>8} {'atol':>5} {'BAD <=':>7} "
        + " ".join(f"{'b=' + str(b):>7}" for b in (1e-3, 1e-2, 0.05, 0.1))
    )
    for e, t in (
        (0.92, 0.02),
        (0.90, 0.03),
        (0.90, 0.05),
        (0.85, 0.05),
        (0.80, 0.10),
        (0.70, 0.10),
        (0.60, 0.15),
    ):
        row = []
        for b in (1e-3, 1e-2, 0.05, 0.1):
            plan = make_plan(
                dict(
                    expected=e,
                    atol=t,
                    bounds=(0, 1),
                    side="greater",
                    failure_prob=1e-8,
                    miss_prob=b,
                )
            )
            row.append(ceil(point_floors(plan.config, plan.properties, x)[0]))
        print(f"   {e:8.2f} {t:5.2f} {e - 2 * t:7.2f} " + " ".join(f"{r:>7}" for r in row))
    print()


def clipped_draws(pool, lo, hi, f=None):
    vals = np.clip(pool if f is None else f(pool), lo, hi)
    return vals


def statistic_table(pools):
    print("C. Choice of statistic / bounds on the shared problems (healthy pass, broken fail)")
    print(
        f"   {'statistic':44} {'claim':22} {'floor':>9} {'fw':>12} {'grapa':>12} "
        f"{'detects r>=':>11}"
    )
    rows = []
    lr = PROBLEMS["linreg_sgd"].claim
    for c in (1.0, 0.5, 0.2, 0.1, 0.05):
        rows.append(
            (
                f"linreg: min(dist, {c}), bounds (0, {c})",
                "<= 0.02 +- 0.01",
                {**lr, "bounds": (0.0, c)},
                "linreg_sgd",
                (lambda p, c=c: np.minimum(p, c)),
                c,
            )
        )
    # indicator: not converged := dist > 0.03 (the decision threshold); claim P <= 0.25
    for thr, e, t in ((0.03, 0.1, 0.1), (0.03, 0.2, 0.15), (0.03, 0.3, 0.2)):
        rows.append(
            (
                f"linreg: 1{{dist > {thr}}}",
                f"P <= {e} +- {t}",
                dict(
                    expected=e,
                    atol=t,
                    bounds=(0.0, 1.0),
                    side="less",
                    failure_prob=1e-8,
                    miss_prob=1e-2,
                ),
                "linreg_sgd",
                (lambda p, thr=thr: (p > thr).astype(float)),
                1.0,
            )
        )
    rows.append(
        (
            "linreg: log10(max(dist, 1e-6)), bounds (-6, 0)",
            "<= -2 +- 0.25",
            dict(
                expected=-2.0,
                atol=0.25,
                bounds=(-6.0, 0.0),
                side="less",
                failure_prob=1e-8,
                miss_prob=1e-2,
            ),
            "linreg_sgd",
            (lambda p: np.log10(np.maximum(p, 1e-6))),
            0.0,
        )
    )
    mo = PROBLEMS["moons_mlp"].claim
    rows.append(("moons: accuracy, bounds (0, 1)", ">= 0.90 - 0.03", mo, "moons_mlp", None, 0.0))
    for e, t in ((0.5, 0.2), (0.7, 0.2)):
        rows.append(
            (
                "moons: 1{acc > 0.87}",
                f"P >= {e} - {t}",
                dict(
                    expected=e,
                    atol=t,
                    bounds=(0.0, 1.0),
                    side="greater",
                    failure_prob=1e-8,
                    miss_prob=1e-2,
                ),
                "moons_mlp",
                (lambda p: (p > 0.87).astype(float)),
                0.0,
            )
        )
    me = PROBLEMS["metropolis_mean"].claim
    for lo, hi in ((-4.0, 5.0), (-1.0, 2.0), (-0.5, 1.5), (0.0, 1.0)):
        rows.append(
            (
                f"mcmc: clip(est, {lo}, {hi})",
                "== 0.5 +- 0.15",
                {**me, "bounds": (lo, hi)},
                "metropolis_mean",
                (lambda p, lo=lo, hi=hi: np.clip(p, lo, hi)),
                None,
            )
        )
    for label, _text, claim, prob, f, _worst in rows:
        plan = make_plan(claim)
        h = pools[f"{prob}/healthy"] if f is None else f(pools[f"{prob}/healthy"])
        b = pools[f"{prob}/broken"] if f is None else f(pools[f"{prob}/broken"])
        fl = point_floors(plan.config, plan.properties, float(h.mean()))[0]
        fb = point_floors(plan.config, plan.properties, float(b.mean()))[1]
        out = []
        for design in (FRAMEWORK, GRAPA):
            nh, ph = simulate(h, plan, design, trials=100, seed=1)
            nb, pb = simulate(b, plan, design, trials=100, seed=1)
            flag = "" if ph.all() and not pb.any() else "!"
            out.append(f"{nh.mean():5.1f}/{nb.mean():5.1f}{flag}")
        # smallest catastrophe rate (mass at the far end of the range) that a
        # pass still rules out: r = (x - m) / (x - worst)
        x = float(h.mean())
        lo_b, hi_b = claim["bounds"]
        rr = []
        for m, s in bad_regions(plan.config):
            worst_v = lo_b if s == 1 else hi_b
            rr.append((x - m) / (x - worst_v))
        r = f"{min(rr):.3f}"
        cl = f"{plan.config.side[:4]} {claim['expected']} tol {claim['atol']}"
        print(
            f"   {label:44} {cl:22} {ceil(fl):>4}/{ceil(fb):<4} {out[0]:>12} {out[1]:>12} {r:>11}",
            flush=True,
        )
    print()


def averaging_table():
    print("D. Averaging k runs into one sample (runs used = k x samples), moons-like:")
    print("   healthy 0.948, BAD 0.84, bounds (0, 1); with var: run sd 0.032 declared")
    d, s2 = 0.108, 0.032**2
    for k in (1, 2, 4, 8):
        nb = math.log(100) / math.log(0.948 / 0.84)
        nv = math.log(100) / math.log(1 + k * d * d / s2)
        print(
            f"   k={k}: bounds floor {math.ceil(nb) * k:4d} runs, variance floor "
            f"{math.ceil(nv) * k:3d} runs"
        )
    print()


def main():
    pools = load_pools()
    catastrophe_table()
    moons_tolerance_table()
    averaging_table()
    statistic_table(pools)


if __name__ == "__main__":
    main()
