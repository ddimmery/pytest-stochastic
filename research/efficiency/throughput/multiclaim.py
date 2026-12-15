"""Several claims on one expensive replicate (amortisation).

Part 1 -- savings.  One moons training run yields four statistics, each with
its own claim:

    accuracy     >= 0.90  atol 0.03  bounds (0, 1)    (the docs' claim)
    test Brier   <= 0.08  atol 0.02  bounds (0, 1)
    train loss   <= 0.25  atol 0.05  bounds (0, 1)    (final loss, clipped at 1)
    weight norm  <= 12    atol 1     bounds (0, 20)   ("weights stay tame")

all with failure_prob 1e-8 / 4 (family-wise 1e-8 by a union bound) and
miss_prob 1e-2.  Four separate tests pay sum_j N_j training runs; one
multi-output test pays max_j N_j (or, stopping at the first failure, less).

Part 2 -- error rates of the multi-claim runner on a cheap synthetic
4-output distribution with correlated coordinates, at budgets large enough
to measure (failure_prob = miss_prob = 0.1 per claim).

    uv run python research/efficiency/throughput/multiclaim.py   # ~3 min
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from baseline import plan_for  # noqa: E402
from batched import moons_batch  # noqa: E402
from engine import BatchSource, fixed, run_claims  # noqa: E402

NAMES = ("accuracy", "brier", "train_loss", "weight_norm")


def moons_suite(variant):
    def f(rngs):
        t = moons_batch(rngs, variant)
        return np.stack(
            [t.final, t.extras["brier"], np.minimum(t.curve[:, -1], 1.0), t.extras["weight_norm"]],
            axis=1,
        )

    return f


def moons_plans(J=4, fp=1e-8):
    common = dict(failure_prob=fp / J, miss_prob=1e-2)
    claims = [
        dict(expected=0.90, atol=0.03, bounds=(0.0, 1.0), side="greater"),
        dict(expected=0.08, atol=0.02, bounds=(0.0, 1.0), side="less"),
        dict(expected=0.25, atol=0.05, bounds=(0.0, 1.0), side="less"),
        dict(expected=12.0, atol=1.0, bounds=(0.0, 20.0), side="less"),
    ]
    return [plan_for({**c, **common}) for c in claims]


def part1(seeds=range(1000, 1020)):
    plans = moons_plans()
    print("Part 1: four claims on one moons training run (20 seeds each)")
    for variant in ("healthy", "broken"):
        per = []
        shared, first_fail, secs = [], [], []
        for s in seeds:
            res = run_claims(BatchSource(moons_suite(variant), s, fixed(8)), plans, NAMES)
            per.append([c.n for c in res.claims])
            verdicts = [c.passed for c in res.claims]
            shared.append(res.used)
            fails = [c.n for c in res.claims if not c.passed]
            first_fail.append(min(fails) if fails else res.used)
            secs.append(res.seconds)
        per = np.array(per)
        sep = per.sum(axis=1)
        print(f"  {variant}: verdicts (last seed) {dict(zip(NAMES, verdicts))}")
        print(
            "    N per claim (mean): "
            + ", ".join(f"{n}={m:.1f}" for n, m in zip(NAMES, per.mean(0)))
        )
        print(
            f"    separate tests: {sep.mean():.1f} runs; shared: {np.mean(shared):.1f} runs "
            f"(x{np.mean(sep / np.array(shared)):.2f}); shared, stop at first failure: "
            f"{np.mean(first_fail):.1f} runs (x{np.mean(sep / np.array(first_fail)):.2f})"
        )
    # Cost of splitting failure_prob four ways for the accuracy claim alone.
    for fp_split in (1, 4):
        p = moons_plans(J=fp_split)[0]
        ns = [
            run_claims(
                BatchSource(lambda r: moons_suite("healthy")(r)[:, :1], s, fixed(8)), [p]
            ).used
            for s in list(seeds)[:5]
        ]
        print(
            f"  accuracy claim alone, failure_prob=1e-8/{fp_split}: N = {np.mean(ns):.1f} (5 seeds)"
        )


def synthetic(means):
    means = np.asarray(means)

    def f(rngs):
        out = np.empty((len(rngs), len(means)))
        for k, r in enumerate(rngs):
            u = r.random()
            v = r.random(len(means))
            out[k] = 0.5 * (u < means) + 0.5 * (v < means)  # mean = means, correlated
        return out

    return f


def part2(trials=1000):
    sides = ("greater", "less", "two-sided", "greater")
    plans = [
        plan_for(
            dict(
                expected=0.5, atol=0.1, bounds=(0.0, 1.0), side=s, failure_prob=0.1, miss_prob=0.1
            )
        )
        for s in sides
    ]
    print(
        f"\nPart 2: error rates, 4 correlated claims, failure_prob = miss_prob = 0.1 each "
        f"({trials} trials per scenario)"
    )
    # OK boundary for every claim: mean exactly 0.5.
    scen = {
        "all at OK boundary (0.5)": [0.5, 0.5, 0.5, 0.5],
        "claim 0 at BAD boundary (0.3), rest OK": [0.3, 0.5, 0.5, 0.5],
        "claim 2 at BAD boundary (0.7), rest OK": [0.5, 0.5, 0.7, 0.5],
        "every claim at a BAD boundary": [0.3, 0.7, 0.7, 0.3],
    }
    mismatches = 0
    for label, means in scen.items():
        fails = np.zeros(4)
        any_fail = 0
        overall_pass = 0
        ns = []
        for t in range(trials):
            f = synthetic(means)
            res = run_claims(BatchSource(f, 50_000 + t, fixed(128)), plans)
            v = np.array([c.passed for c in res.claims])
            if t < 100:  # each claim alone, on its own column of the same stream
                for j, p in enumerate(plans):
                    alone = run_claims(
                        BatchSource(lambda r, j=j: f(r)[:, j], 50_000 + t, fixed(128)), [p]
                    )
                    a = alone.claims[0]
                    mismatches += (a.passed, a.n) != (res.claims[j].passed, res.claims[j].n)
            fails += ~v
            any_fail += (~v).any()
            overall_pass += v.all()
            ns.append(res.used)
        rate = fails / trials
        print(
            f"  {label}: P(claim fails) = {np.round(rate, 3).tolist()}, "
            f"P(any fails) = {any_fail / trials:.3f}, P(all pass) = {overall_pass / trials:.3f}, "
            f"mean N = {np.mean(ns):.0f}"
        )
    print(
        f"  claim verdicts and n differing from the claim run alone (first 100 trials of each "
        f"scenario, 4 claims): {mismatches}"
    )


if __name__ == "__main__":
    part1()
    part2()
