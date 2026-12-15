"""End-to-end error rates of the multilevel test at measurable budgets.

failure_prob = miss_prob = 0.1.  Each null is a distribution of coupled
replicates built from the bank (its empirical distribution is the truth):

pass side (P(pass) must be <= 0.1 whenever the declarations hold)
  shift      all levels shifted so that E[f_L] sits on the BAD boundary;
  flatten    corrections scaled by s (staying inside the declared range),
             level 0 shifted so that E[f_L] sits on the boundary -- the
             cheap level looks *better* than under "shift";
  collapse   the late-failure adversary: truncated levels exactly healthy,
             f_L set to the far bound of the metric on a fraction p of
             replicates, p chosen to put E[f_L] on the boundary.  This
             VIOLATES the declared correction range; a violation is only
             seen on a full run that collapsed.
fail side (P(fail) must be <= 0.1)
  ok         all levels shifted so that E[f_L] = expected.

The unmodified framework (bounds only) is run on the same nulls.

Because pass also requires the running estimate to satisfy the tolerance
rule, end-to-end P(pass) at a BAD boundary is far below miss_prob whatever
the evidence does.  The second block therefore checks the evidence itself,
the anytime-valid core: each trial keeps sampling (MLMC allocation, never
stopping) for ``--horizon`` replicates and records whether the combined
pass evidence ever crossed 1/miss_prob (pass-side nulls) or the fail
evidence ever crossed 1/failure_prob ("ok" null).  Ville's inequality says
both rates are <= 0.1 when the declarations hold.

    uv run python research/efficiency/multifidelity/sim_errors.py [--trials 300]
"""

from __future__ import annotations

import argparse

import numpy as np
from common import PROBLEMS, costs, metric, plan_for
from mf import Level, MultilevelTest, alloc_mlmc, make_config, run_multilevel

from pytest_stochastic.runtime import run_test
from pytest_stochastic.sequential import bad_regions

CASES = {
    # problem: (level index, declared correction range, scale for "flatten")
    "moons_mlp": (0, (0.0, 0.25), 0.3),
    "linreg_sgd": (2, (-0.1, 0.0), 0.3),
    "metropolis_mean": (4, (-0.3, 0.3), 0.3),
}
BUDGET = dict(failure_prob=0.1, miss_prob=0.1)


def null_bank(name, kind, rng):
    p = PROBLEMS[name]
    claim = dict(p.claim, **BUDGET)
    cfg = make_config(claim)
    k, _, s = CASES[name]
    M = metric(name, "healthy").copy()
    a, b = claim["bounds"]
    bad, sign = bad_regions(cfg)[0]  # moons: below; linreg: above; MCMC: lower region
    target = cfg.expected if kind == "ok" else bad
    collapsed = np.zeros(len(M), bool)
    if kind in ("shift", "ok"):
        M += target - M[:, -1].mean()
    elif kind == "flatten":
        d = M[:, -1] - M[:, k]
        M[:, -1] = M[:, k] + s * d
        M[:, [k, -1]] += target - M[:, -1].mean()  # (only levels k and L are used)
    elif kind == "collapse":
        far = a if sign == 1 else b
        mu = M[:, -1].mean()
        q = (mu - target) / (mu - far)
        # the most damaging collapses for the cheap test are the ones its
        # full runs are least likely to see: a fraction q of replicates
        n_c = int(np.ceil(q * len(M)))
        idx = rng.choice(len(M), n_c, replace=False)
        collapsed[idx] = True
        # collapse value between `far` and mu that puts the mean exactly on target
        M[idx, -1] = (len(M) * target - M[~collapsed, -1].sum()) / n_c
    assert np.all((M[:, [k, -1]] >= a - 1e-9) & (M[:, [k, -1]] <= b + 1e-9)), (name, kind)
    return M, cfg, claim, collapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--horizon", type=int, default=150)
    args = ap.parse_args()
    crossing = []
    rng = np.random.default_rng(3)
    print(f"budgets failure_prob = miss_prob = 0.1; {args.trials} trials per row\n")
    print(
        f"{'problem':16} {'null':9} {'design':28} {'P(pass)':>8} {'P(fail)':>8} "
        f"{'P(viol)':>8} {'undec':>6} {'full runs':>9} {'cost':>8}"
    )
    for name, (k, rng_, _) in CASES.items():
        C = costs(name)
        p = PROBLEMS[name]
        a, b = p.claim["bounds"]
        for kind in ("shift", "flatten", "collapse", "ok"):
            M, cfg, claim, _ = null_bank(name, kind, rng)
            d = M[:, -1] - M[:, k]
            holds = bool(np.all((d >= rng_[0] - 1e-12) & (d <= rng_[1] + 1e-12)))
            levels = [Level(bounds=(a, b)), Level(bounds=rng_)]
            test = MultilevelTest(cfg, levels)

            def draw(lv, r, M=M):
                row = M[r.integers(len(M))]
                return float(row[k]) if lv == 0 else float(row[-1] - row[k])

            res = [
                run_multilevel(
                    test, draw, [C[k], C[-1]], np.random.default_rng(t), max_cost=300 * C[-1]
                )
                for t in range(args.trials)
            ]
            o = [r[0] for r in res]
            lab = f"l{p.checkpoints[k]} corr in {rng_}" + ("" if holds else " (false)")
            print(
                f"{name:16} {kind:9} {lab:28} {np.mean([x == 'pass' for x in o]):8.3f} "
                f"{np.mean([x == 'fail' for x in o]):8.3f} "
                f"{np.mean([x == 'violation' for x in o]):8.3f} "
                f"{np.mean([x == 'undecided' for x in o]):6.3f} "
                f"{np.mean([r[2][1] for r in res]):9.1f} {np.mean([r[1] for r in res]):8.0f}",
                flush=True,
            )
            # evidence crossing, no stopping
            hits = 0
            for t in range(args.trials):
                test.reset()
                r = np.random.default_rng(50_000 + t)
                for _ in range(args.horizon):
                    lv = alloc_mlmc(test, [C[k], C[-1]])
                    if test.update(lv, draw(lv, r)) == "violation":
                        break
                    crossed = all(test.pass_done) if kind != "ok" else test.ok_rejected
                    if crossed:
                        hits += 1
                        break
            crossing.append((name, kind, lab, hits / args.trials, int(np.sum(test.counts))))
            plan = plan_for(claim)
            f = M[:, -1]
            out = [
                run_test(lambda rng: float(f[rng.integers(len(f))]), plan, seed=t)
                for t in range(args.trials)
            ]
            print(
                f"{'':16} {'':9} {'baseline (bounds)':28} "
                f"{np.mean([x.passed for x in out]):8.3f} "
                f"{np.mean([not x.passed for x in out]):8.3f} {'':>8} {'':>6} "
                f"{np.mean([x.n for x in out]):9.1f} {np.mean([x.n for x in out]) * C[-1]:8.0f}",
                flush=True,
            )
    print(
        f"\nevidence crossing within {args.horizon} replicates (never stopping); "
        "Ville bound 0.1 when the declarations hold"
    )
    for name, kind, lab, rate, _ in crossing:
        print(f"{name:16} {kind:9} {lab:34} {rate:6.3f}")


if __name__ == "__main__":
    main()
