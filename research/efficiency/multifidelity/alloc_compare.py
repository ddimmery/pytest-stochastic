"""Greedy (evidence-per-cost) vs MLMC sqrt(V/C) allocation, and a fixed
minimum number of full runs, on moons designs.

    uv run python research/efficiency/multifidelity/alloc_compare.py
"""

import numpy as np
from common import PROBLEMS, costs, level_sampler, metric
from mf import Level, MultilevelTest, alloc_greedy, alloc_mlmc, make_config, run_multilevel

name = "moons_mlp"
p = PROBLEMS[name]
C = costs(name)
Mh = metric(name, "healthy")
cfg = make_config(p.claim)


def with_min_full(n_full):
    def alloc(test, costs_):
        if test.counts[-1] < n_full and test.counts[0] > 0:
            return len(costs_) - 1
        return alloc_greedy(test, costs_)

    return alloc


designs = [
    ("l10 corr in (0, 0.25)", (0, 5), [Level(bounds=(0, 1)), Level(bounds=(0.0, 0.25))]),
    (
        "l40 corr in (0, 0.15) +var",
        (2, 5),
        [
            Level(bounds=(0, 1), variance=(2 * Mh[:, 2].std()) ** 2),
            Level(bounds=(0.0, 0.15), variance=(2 * (Mh[:, 5] - Mh[:, 2]).std()) ** 2),
        ],
    ),
]
print(f"{'design':30} {'allocation':16} {'cost':>7} {'n by level':>12} {'pass':>5}")
for label, ks, levels in designs:
    test = MultilevelTest(cfg, levels)
    for an, alloc in (
        ("greedy", alloc_greedy),
        ("mlmc sqrt(V/C)", alloc_mlmc),
        ("greedy, >=10 full", with_min_full(10)),
        ("greedy, >=21 full", with_min_full(21)),
    ):
        res = [
            run_multilevel(
                test, level_sampler(Mh, ks), [C[k] for k in ks], np.random.default_rng(t), alloc
            )
            for t in range(40)
        ]
        nl = np.mean([r[2] for r in res], 0)
        print(
            f"{label:30} {an:16} {np.mean([r[1] for r in res]):7.0f} "
            f"{nl[0]:6.1f}/{nl[1]:4.1f} {np.mean([r[0] == 'pass' for r in res]):5.2f}",
            flush=True,
        )
