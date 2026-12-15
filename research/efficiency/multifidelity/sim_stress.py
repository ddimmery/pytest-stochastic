"""Stress test of the split-infimum e-process at the hardest nulls.

Two levels, level 0 on [0, 1], correction on [-0.2, 0.2], claim
expected = 0.6, atol = 0.05, side = "greater" (BAD boundary m = 0.5),
miss_prob = 0.1.  Each level's samples are two-point distributions at the
ends of its declared range (the betting factors are then exact martingales,
where Ville's bound is nearly tight), with means mu_0 + mu_1 = m split in
several ways.  We record how often the pass evidence *ever* crosses 1/0.1
within the horizon, under greedy and MLMC allocation and a level-cost ratio
of 1:10.  Must be <= 0.1.

    uv run python research/efficiency/multifidelity/sim_stress.py [--trials 400]
"""
import argparse

import numpy as np
from mf import Level, MultilevelTest, alloc_greedy, alloc_mlmc, make_config

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=400)
ap.add_argument("--horizon", type=int, default=150)
args = ap.parse_args()
claim = dict(expected=0.6, atol=0.05, bounds=(0.0, 1.0), side="greater",
             failure_prob=0.1, miss_prob=0.1)
cfg = make_config(claim)
levels = [Level(bounds=(0.0, 1.0)), Level(bounds=(-0.2, 0.2))]
test = MultilevelTest(cfg, levels)
m = 0.5
print(f"{'mu_0':>5} {'mu_1':>5} {'allocation':>10} {'P(cross)':>9}")
for mu1 in (-0.15, 0.0, 0.15):
    mu0 = m - mu1
    for an, alloc in (("greedy", alloc_greedy), ("mlmc", alloc_mlmc)):
        hits = 0
        for t in range(args.trials):
            r = np.random.default_rng(t)
            test.reset()
            for _ in range(args.horizon):
                k = alloc(test, [1.0, 10.0])
                if k == 0:
                    x = float(r.random() < mu0)
                else:
                    x = 0.2 if r.random() < (mu1 + 0.2) / 0.4 else -0.2
                test.update(k, x)
                if all(test.pass_done):
                    hits += 1
                    break
        print(f"{mu0:5.2f} {mu1:5.2f} {an:>10} {hits / args.trials:9.3f}", flush=True)
