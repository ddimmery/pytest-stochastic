"""Measured wall time of whole tests: serial vs batched vs process pool.

For each shared problem (bounds declaration, healthy and broken) and three
root seeds, runs the same test through

* ``serial``   -- the unbatched ``Problem.sample``, one replicate per call;
* ``K=8``, ``K=64`` -- the batched implementation, fixed round sizes;
* ``planned``  -- batched, first round 1.1 x n(pilot mean), then K = 8;
* ``pool W=2`` -- unbatched, the main process plus one worker process
  (a pool created once and reused, and a pool created per test);

checks that every source gives the identical verdict and n, and reports
mean wall seconds.  One core per process (OPENBLAS_NUM_THREADS=1).

    uv run python research/efficiency/throughput/timing.py   # ~2 min, uses 2 cores
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import functools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from batched import batch_sampler  # noqa: E402
from engine import BatchSource, PoolSource, SerialSource, fixed, planned, run_single  # noqa: E402
from problems import PROBLEMS  # noqa: E402
from rounds import LMAX, stop_n  # noqa: E402
from streams import declarations  # noqa: E402

SEEDS = (1000, 1001, 1002)


def main():
    data = json.loads((HERE / "results" / "streams.json").read_text())
    ex = ProcessPoolExecutor(max_workers=1)
    ex.submit(int, 0).result()  # warm the persistent pool
    print(
        f"{'problem':16} {'variant':8} {'N':>5} "
        + " ".join(f"{c:>10}" for c in ("serial", "K=8", "K=64", "planned", "pool", "pool+start"))
    )
    print(f"{'':16} {'':8} {'':>5} " + " ".join(f"{'s (x)':>10}" for _ in range(6)))
    for name, prob in PROBLEMS.items():
        plan = declarations(name)["bounds"]
        n_hat = stop_n(plan, np.full(LMAX, np.mean(data[name]["pilot"])))[0]
        for variant in ("healthy", "broken"):
            bf = batch_sampler(name, variant)
            sf = functools.partial(prob.sample, variant=variant)
            makers = {
                "serial": lambda s: SerialSource(sf, s),
                "K=8": lambda s: BatchSource(bf, s, fixed(8)),
                "K=64": lambda s: BatchSource(bf, s, fixed(64)),
                "planned": lambda s: BatchSource(bf, s, planned(int(np.ceil(1.1 * n_hat)), 8)),
                "pool": lambda s: PoolSource(sf, s, 2, executor=ex),
                "pool+start": lambda s: PoolSource(sf, s, 2),
            }
            secs = {k: [] for k in makers}
            outcomes = set()
            ns = []
            for s in SEEDS:
                for k, mk in makers.items():
                    res = run_single(mk(s), plan)
                    secs[k].append(res.seconds)
                    c = res.claims[0]
                    outcomes.add((s, c.passed, c.n))
                ns.append(c.n)
            assert len(outcomes) == len(SEEDS), f"sources disagree: {sorted(outcomes)}"
            base = np.mean(secs["serial"])
            print(
                f"{name:16} {variant:8} {np.mean(ns):5.1f} "
                + " ".join(f"{np.mean(v):5.2f}({base / np.mean(v):3.1f})" for v in secs.values()),
                flush=True,
            )
    ex.shutdown()
    print("\nAll sources gave identical (verdict, n) for every seed.")


if __name__ == "__main__":
    main()
