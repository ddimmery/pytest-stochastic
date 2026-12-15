"""Pools of final statistics for the three shared problems.

Each pool is N independent full replicates (healthy and broken) of
``problem.sample``; later scripts resample from them to measure how many
replicates an e-process design uses.  Also records the variance declaration
the baseline uses, (2 sd)^2 with sd from 40 healthy runs at seed 0.

    uv run python research/efficiency/limits/pools.py   # writes pools.npz (~2 min)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from problems import PROBLEMS  # noqa: E402

N = {"moons_mlp": 1000, "linreg_sgd": 1000, "metropolis_mean": 600}


def baseline_sd(prob) -> float:
    r = np.random.default_rng(0)
    return float(np.std([prob.sample(r) for _ in range(40)]))


def main():
    out = {}
    for name, prob in PROBLEMS.items():
        t = time.time()
        out[f"{name}/sd40"] = baseline_sd(prob)
        for variant in ("healthy", "broken"):
            rng = np.random.default_rng([7, len(name), 0 if variant == "healthy" else 1])
            out[f"{name}/{variant}"] = np.array(
                [prob.sample(rng, variant) for _ in range(N[name])]
            )
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    np.savez(HERE / "pools.npz", **out)
    for k, v in out.items():
        if np.ndim(v):
            print(
                f"{k:28} n={len(v)} mean={v.mean():.5f} sd={v.std():.5f} "
                f"min={v.min():.5f} max={v.max():.5f}"
            )
        else:
            print(f"{k:28} {v:.5f}")


if __name__ == "__main__":
    main()
