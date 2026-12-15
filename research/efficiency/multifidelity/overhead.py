"""Bookkeeping time of the multilevel test per replicate (update + greedy
allocation), to set against the cost of one training run.

    uv run python research/efficiency/multifidelity/overhead.py
"""

import time

import numpy as np
from common import PROBLEMS, costs, level_sampler, metric
from mf import Level, MultilevelTest, make_config, run_multilevel

for name, ks, lv in (
    ("moons_mlp", (0, 5), [Level(bounds=(0, 1)), Level(bounds=(0.0, 0.25))]),
    ("linreg_sgd", (2, 5), [Level(bounds=(0, 1)), Level(bounds=(-0.1, 0.0))]),
    (
        "linreg_sgd",
        (2, 3, 5),
        [Level(bounds=(0, 1)), Level(bounds=(-0.1, 0.0)), Level(bounds=(-0.01, 0.01))],
    ),
):
    C = costs(name)
    t = MultilevelTest(make_config(PROBLEMS[name].claim), lv)
    t0, reps = time.perf_counter(), 0
    for s in range(5):
        out = run_multilevel(
            t,
            level_sampler(metric(name, "healthy"), ks),
            [C[k] for k in ks],
            np.random.default_rng(s),
        )
        reps += out[2].sum()
    print(
        f"{name} {len(ks)} levels: {1e3 * (time.perf_counter() - t0) / reps:.1f} ms per replicate"
    )
