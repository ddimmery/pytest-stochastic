"""Wall time when a replicate is latency-bound (it waits on a GPU, a remote
job, a subprocess) rather than CPU-bound in this process.

The replicate sleeps ``T`` seconds and returns a draw that mimics the moons
accuracy (0.947 + 0.017 z, clipped to [0, 1]; the healthy case) or a
broken procedure (0.82 + 0.03 z).  Replicates run on a thread pool with W
in flight (the main thread plus W - 1 workers) through ``PoolSource``; this
exercises the in-order consumption, cancellation and waste accounting at
large W without using CPU.  The test is the docs' bounds-only accuracy claim.

    uv run python research/efficiency/throughput/latency.py   # ~1 min, ~no CPU
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from baseline import plan_for  # noqa: E402
from engine import PoolSource, SerialSource, run_single  # noqa: E402
from problems import PROBLEMS  # noqa: E402

T = 0.2


def replicate(rng, mean=0.947, sd=0.017):
    v = float(np.clip(mean + sd * rng.standard_normal(), 0.0, 1.0))
    time.sleep(T)
    return v


def broken(rng):
    return replicate(rng, 0.82, 0.03)


def main():
    plan = plan_for(PROBLEMS["moons_mlp"].claim)
    print(
        f"replicate latency T = {T}s; columns: wall s, speed-up, rounds-equivalent "
        "(wall / T), replicates computed / N"
    )
    for label, f in (("healthy", replicate), ("broken", broken)):
        ref = run_single(SerialSource(f, 7), plan)
        print(
            f"  {label}: N = {ref.n}, verdict = {'pass' if ref.passed else 'fail'}, "
            f"serial {ref.seconds:.2f}s"
        )
        for W in (8, 64):
            with ThreadPoolExecutor(max_workers=W - 1) as ex:
                list(ex.map(time.sleep, [0.01] * (W - 1)))  # start the threads
                res = run_single(PoolSource(f, 7, W, executor=ex), plan)
            assert (res.passed, res.n) == (ref.passed, ref.n)
            print(
                f"    W={W:3d}: {res.seconds:.3f}s  x{ref.seconds / res.seconds:5.1f}  "
                f"{res.seconds / T:5.1f}  {res.computed / res.n:.2f}"
            )


if __name__ == "__main__":
    main()
