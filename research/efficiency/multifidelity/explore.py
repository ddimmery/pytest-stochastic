"""Level statistics of the shared problems: mean/sd of the metric at each
checkpoint, of the corrections f_L - f_l, and of the level differences.

    uv run python research/efficiency/multifidelity/explore.py [--runs 60]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from problems import PROBLEMS

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=60)
args = ap.parse_args()
for name, p in PROBLEMS.items():
    for v in ("healthy", "broken"):
        rng = np.random.default_rng(7)
        t0 = time.perf_counter()
        M = np.array([p.run(rng, v).metric for _ in range(args.runs)])
        dt = (time.perf_counter() - t0) / args.runs
        f = M[:, -1]
        print(
            f"\n{name} {v}  time/run={dt * 1e3:.1f}ms  final mean={f.mean():.4f} sd={f.std():.4f} min={f.min():.4f} max={f.max():.4f}"
        )
        print(
            f"{'ck':>6} {'mean':>8} {'sd':>8} {'sd(fL-fl)':>10} {'max|fL-fl|':>10} {'sd(fl-fl-1)':>11} {'corr':>6}"
        )
        for k, c in enumerate(p.checkpoints):
            d = f - M[:, k]
            dd = M[:, k] - M[:, k - 1] if k else M[:, 0]
            r = np.corrcoef(M[:, k], f)[0, 1] if k < len(p.checkpoints) - 1 else 1.0
            print(
                f"{c:6d} {M[:, k].mean():8.4f} {M[:, k].std():8.4f} {d.std():10.4f} {np.abs(d).max():10.4f} {dd.std():11.4f} {r:6.2f}"
            )
