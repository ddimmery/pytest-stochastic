"""Rounds vs waste: how many rounds of parallel replicates a verdict takes.

Works from results/streams.json (run streams.py first).  The verdict and N
of a run do not depend on how replicates are grouped into rounds, so every
schedule is evaluated on the same 30 streams per case:

* earliest possible verdict: the smallest n at which a pass (fail) can be
  certified at all (every sample at the most favourable value), and the n
  at which it is certified if every sample equals the pilot mean;
* hard capacity K (K replicates per round, a round costs one replicate's
  wall time): rounds = ceil(N / K), waste = K * rounds - N;
* elastic capacity (any round size, one replicate's wall time per round,
  pay per replicate): planned schedules -- doubling from the earliest
  possible n, and re-planning each round from a bootstrap of the pilot
  ("tune-mode") values, then of the values observed so far.

    uv run python research/efficiency/throughput/rounds.py   # ~1 min
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from engine import ceil_div  # noqa: E402
from problems import PROBLEMS  # noqa: E402
from streams import declarations  # noqa: E402

from pytest_stochastic.sequential import SequentialTest  # noqa: E402

LMAX = 2048


def new_test(plan):
    return SequentialTest(plan.config, plan.properties, plan.alpha_seq, plan.beta_seq)


def stop_n(plan, values):
    t = new_test(plan)
    dec, used = t.update(np.asarray(values, dtype=float))
    return (used if dec else None), dec


def earliest(plan):
    """(n for a pass, n for a fail) with every sample at the most favourable value."""
    c = plan.config
    a, b = c.bounds
    best_pass = {"greater": b, "less": a, "two-sided": c.expected}[c.side]
    best_fail = {"greater": a, "less": b, "two-sided": a}[c.side]
    return stop_n(plan, np.full(LMAX, best_pass))[0], stop_n(plan, np.full(LMAX, best_fail))[0]


def bootstrap_remaining(plan, prefix, pool, rng, B=100):
    """Bootstrap distribution of the replicates still needed after *prefix*."""
    base = new_test(plan)
    if len(prefix):
        dec, _ = base.update(np.asarray(prefix, dtype=float))
        assert dec is None
    out = np.empty(B)
    L = min(LMAX, plan.n_max - len(prefix))
    for k in range(B):
        t = copy.deepcopy(base)
        dec, used = t.update(rng.choice(pool, size=L))
        out[k] = used if dec else L
    return out


def simulate_schedule(N, values, next_size):
    """Rounds and replicates computed when the run stops at N."""
    s, rounds, computed = 0, 0, 0
    while True:
        m = max(1, int(next_size(s, rounds, values[:s])))
        rounds += 1
        computed += m
        if s + m >= N:
            return rounds, computed
        s += m


def main():
    data = json.loads((HERE / "results" / "streams.json").read_text())
    rng = np.random.default_rng(5)
    rows = []
    print("Earliest verdicts and hard-capacity rounds (30 streams per case).")
    print(
        f"{'problem':16} {'case':22} {'n_pass*':>7} {'n_fail*':>7} {'n(x̂)':>6} {'N':>6} "
        + " ".join(f"{'K=' + str(k) + ' rnds':>10} {'waste':>6}" for k in (1, 8, 64))
    )
    for name in PROBLEMS:
        plans = declarations(name)
        pilot = np.array(data[name]["pilot"])
        for key, runs in data[name]["runs"].items():
            _variant, decl = key.split("|")
            plan = plans[decl]
            n_pass, n_fail = earliest(plan)
            n_hat = stop_n(plan, np.full(LMAX, pilot.mean()))[0]
            Ns = np.array([r["n"] for r in runs])
            cap = []
            for K in (1, 8, 64):
                rr = np.array([ceil_div(n, K) for n in Ns])
                cap.append((rr.mean(), (K * rr - Ns).mean()))
            print(
                f"{name:16} {key:22} {n_pass!s:>7} {n_fail!s:>7} {n_hat!s:>6} {Ns.mean():6.1f} "
                + " ".join(f"{r:10.2f} {w:6.1f}" for r, w in cap)
            )

            # Elastic schedules.
            first = min(n_pass or 1, n_fail or 1)

            def doubling(s, r, seen):
                return first if r == 0 else max(s, 1)

            def boot(q, margin=1.0):
                def f(s, r, seen):
                    pool = pilot if len(seen) < 10 else np.asarray(seen)
                    rem = bootstrap_remaining(plan, seen, pool, rng)
                    return int(np.ceil(margin * np.quantile(rem, q)))

                return f

            def point(s, r, seen):
                # data-free first round: 1.1 x the n certified if every
                # replicate scored the pilot mean; then re-plan by bootstrap
                return int(np.ceil(1.1 * n_hat)) if r == 0 else boot(0.9, 1.1)(s, r, seen)

            pol = {
                "doubling": doubling,
                "boot q=0.9": boot(0.9),
                "boot q=0.9 x1.1": boot(0.9, 1.1),
                "1.1 n(x̂)": point,
            }
            res = {}
            for pname, fn in pol.items():
                rr, cc = [], []
                for r in runs:
                    a, b = simulate_schedule(r["n"], r["values"], fn)
                    rr.append(a)
                    cc.append(b / r["n"])
                res[pname] = (np.mean(rr), np.mean(np.array(rr) == 1), np.mean(cc))
            rows.append((name, key, Ns.mean(), res))
    print("\nElastic capacity: mean rounds, P(one round), replicates computed / N.")
    print(f"{'problem':16} {'case':22} {'N':>6} " + " ".join(f"{p:>22}" for p in rows[0][3]))
    for name, key, N, res in rows:
        print(
            f"{name:16} {key:22} {N:6.1f} "
            + " ".join(f"{a:6.2f} {b:6.2f} {c:7.2f}  " for a, b, c in res.values())
        )


if __name__ == "__main__":
    main()
