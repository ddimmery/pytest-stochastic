"""Checks of the prototype runner's reproducibility and error-deferral rules.

* the same root seed gives the same verdict and n with every source and
  every round size (serial, batches of 1/3/8/64, a planned first round,
  pool of 2 processes, thread pool of 8), across 40 seeds of a cheap test;
* an error in a replicate beyond the stopping point is ignored, one before
  it is raised, for every source;
* a value outside the declared bounds is treated like an error.

    uv run python research/efficiency/throughput/check_engine.py   # ~30 s
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from baseline import plan_for  # noqa: E402
from engine import BatchSource, PoolSource, SerialSource, fixed, planned, run_single  # noqa: E402

PLAN = plan_for(
    dict(
        expected=0.5,
        atol=0.1,
        bounds=(0.0, 1.0),
        side="two-sided",
        failure_prob=1e-6,
        miss_prob=1e-2,
    )
)


def one(rng):
    return rng.beta(2.0, 2.0) * 0.9 + 0.08


def many(rngs):
    return np.array([one(r) for r in rngs])


class Raiser:
    """Raises (or returns an out-of-bounds value) at replicate index `at`."""

    def __init__(self, at, kind="raise"):
        self.at, self.kind = at, kind

    def _index(self, rng):
        return rng.bit_generator.seed_seq.spawn_key[0]

    def __call__(self, rng):
        if self._index(rng) == self.at:
            if self.kind == "raise":
                raise ValueError("boom")
            return 7.0
        return one(rng)

    def batch(self, rngs):
        return np.array([self(r) for r in rngs])


def sources(f_one, f_batch, seed, pex, tex):
    return {
        "serial": SerialSource(f_one, seed),
        "batch1": BatchSource(f_batch, seed, fixed(1)),
        "batch3": BatchSource(f_batch, seed, fixed(3)),
        "batch8": BatchSource(f_batch, seed, fixed(8)),
        "batch64": BatchSource(f_batch, seed, fixed(64)),
        "planned": BatchSource(f_batch, seed, planned(50, 4)),
        "procs2": PoolSource(f_one, seed, 2, executor=pex),
        "threads8": PoolSource(f_one, seed, 8, executor=tex),
    }


def main():
    pex = ProcessPoolExecutor(max_workers=1)
    tex = ThreadPoolExecutor(max_workers=7)
    ns = []
    for seed in range(40):
        out = {
            k: (r.passed, r.n)
            for k, r in (
                (k, run_single(s, PLAN)) for k, s in sources(one, many, seed, pex, tex).items()
            )
        }
        assert len(set(out.values())) == 1, (seed, out)
        ns.append(out["serial"][1])
    print(f"reproducibility: 40 seeds x 8 sources identical; N in [{min(ns)}, {max(ns)}]")

    seed = 3
    N = run_single(SerialSource(one, seed), PLAN).n
    for kind in ("raise", "bounds"):
        for at, expect_error in ((N, False), (N + 5, False), (N - 1, True), (0, True)):
            for name, src in sources(
                Raiser(at, kind), Raiser(at, kind).batch, seed, pex, tex
            ).items():
                res = run_single(src, PLAN)
                got_error = res.error is not None
                assert got_error == expect_error, (kind, at, name, res)
                if not got_error:
                    assert res.n == N
    print(
        f"deferral: errors / bound violations at index >= N={N} ignored, before N raised "
        "(8 sources, exceptions and out-of-bounds values)"
    )
    pex.shutdown()
    tex.shutdown()


if __name__ == "__main__":
    main()
