"""Cost of the sequential multilevel test (mf.py) on the shared problems.

Every replicate is resampled from bank.npz.  For each design: mean cost in
procedure steps, mean replicates by level, and outcomes; compared with the
unmodified framework on full runs from the same bank.

    uv run python research/efficiency/multifidelity/sim_levels.py [--trials 60] [--problem NAME]
"""

from __future__ import annotations

import argparse

import numpy as np
from common import PROBLEMS, baseline, costs, level_sampler, metric
from mf import Level, MultilevelTest, alloc_greedy, alloc_mlmc, make_config, run_multilevel

DECLARED = {
    # checkpoint index -> declared range of f_L - f_l (rounded-up versions of
    # what 1500 healthy runs showed; "both" also covers the broken variant)
    "moons_mlp": {
        "main": {0: (0.0, 0.25), 2: (0.0, 0.15), 4: (0.0, 0.10)},
        "margin": {0: (-0.05, 0.25)},
        "both": {4: (-0.1, 0.6)},
    },
    "linreg_sgd": {
        "main": {2: (-0.1, 0.0), 3: (-0.01, 0.01)},
        "margin": {2: (-0.1, 0.01)},
        "both": {3: (-0.05, 0.05)},
    },
    "metropolis_mean": {"main": {3: (-0.5, 0.5), 4: (-0.3, 0.3)}, "margin": {}, "both": {}},
}


def designs(name, M):
    """(label, checkpoint indices, levels) for each design of a problem.
    Variances, where declared, are (2 sd)^2 of the healthy level, like the
    baseline's declaration."""
    p = PROBLEMS[name]
    a, b = p.claim["bounds"]
    sd = lambda k: M[:, k].std()  # noqa: E731
    sdd = lambda k: (M[:, -1] - M[:, k]).std()  # noqa: E731
    L = M.shape[1] - 1
    D = DECLARED[name]
    ck = p.checkpoints
    out = []
    k0 = min(D["main"])
    out.append(
        (
            f"l{ck[k0]} corr bounds-only",
            (k0, L),
            [Level(bounds=(a, b)), Level(bounds=(a - b, b - a))],
        )
    )
    for group in ("main", "margin", "both"):
        for k, r in D[group].items():
            out.append((f"l{ck[k]} corr in {r}", (k, L), [Level(bounds=(a, b)), Level(bounds=r)]))
    for k, r in D["main"].items():
        out.append(
            (
                f"l{ck[k]} corr in {r} +var",
                (k, L),
                [
                    Level(bounds=(a, b), variance=(2 * sd(k)) ** 2),
                    Level(bounds=r, variance=(2 * sdd(k)) ** 2),
                ],
            )
        )
    k1, k2 = sorted(D["main"])[:2]
    d12 = M[:, k2] - M[:, k1]
    r12 = (
        float(np.floor(min(0.0, 2 * d12.min()) * 100) / 100),
        float(np.ceil(max(0.0, 2 * d12.max()) * 100) / 100),
    )
    out.append(
        (
            f"3-lvl l{ck[k1]},l{ck[k2]} mid in {r12}",
            (k1, k2, L),
            [Level(bounds=(a, b)), Level(bounds=r12), Level(bounds=D["main"][k2])],
        )
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--problem", default=None)
    ap.add_argument("--alloc", default="greedy", choices=("greedy", "mlmc"))
    args = ap.parse_args()
    alloc = alloc_greedy if args.alloc == "greedy" else alloc_mlmc
    names = [args.problem] if args.problem else list(PROBLEMS)
    for name in names:
        p = PROBLEMS[name]
        C = costs(name)
        Mh = metric(name, "healthy")
        cfg = make_config(p.claim)
        sd = Mh[:, -1].std()
        print(f"\n== {name}  (C_L = {C[-1]:.0f})")
        print(
            f"{'design':38} {'variant':8} {'cost':>8} {'x base':>7} {'n by level':>22} "
            f"{'pass':>5} {'fail':>5} {'viol':>5} {'undec':>5}"
        )
        for variant in ("healthy", "broken"):
            M = metric(name, variant)
            for decl, var in (("bounds", None), ("var=(2sd)^2", (2 * sd) ** 2)):
                n, pr, _ = baseline(name, variant, args.trials, var)
                if var is None:
                    base_cost = n * C[-1]
                print(
                    f"{'baseline ' + decl:38} {variant:8} {n * C[-1]:8.0f} "
                    f"{base_cost / (n * C[-1]):7.2f} {n:22.1f} {pr:5.2f}"
                )
            for label, ks, levels in designs(name, Mh):
                test = MultilevelTest(cfg, levels)
                draw = level_sampler(M, ks)
                cl = [C[k] for k in ks]
                trials = args.trials if len(ks) == 2 else max(5, args.trials // 4)
                res = [
                    run_multilevel(
                        test,
                        draw,
                        cl,
                        np.random.default_rng(10_000 + t),
                        alloc,
                        max_cost=200 * C[-1],
                    )
                    for t in range(trials)
                ]
                outc = [r[0] for r in res]
                cost = np.mean([r[1] for r in res])
                nl = np.mean([r[2] for r in res], axis=0)
                frac = lambda s: np.mean([o == s for o in outc])  # noqa: E731
                print(
                    f"{label:38} {variant:8} {cost:8.0f} {base_cost / cost:7.2f} "
                    f"{'/'.join(f'{x:.1f}' for x in nl):>22} {frac('pass'):5.2f} "
                    f"{frac('fail'):5.2f} {frac('violation'):5.2f} {frac('undecided'):5.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
