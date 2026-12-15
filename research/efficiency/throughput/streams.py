"""Stopping times N of the current sequential test on the shared problems.

For every problem / variant / declaration and 30 root seeds, runs the
unchanged ``SequentialTest`` on the per-replicate-seeded stream (computed
by the batched implementations, K = 64 per call, shared between the two
declarations through a replicate cache) and stores the verdict, N and the
first N values.  The round analysis (rounds.py) works from these.

    uv run python research/efficiency/throughput/streams.py   # ~2-3 min, writes results/streams.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from baseline import plan_for  # noqa: E402
from batched import batch_sampler, replicate_rng  # noqa: E402
from engine import BatchSource, CachedSource, fixed, run_single  # noqa: E402
from problems import PROBLEMS  # noqa: E402

TRIALS = 30
PILOT = 20  # "tune-mode" pilot runs of the healthy procedure


def declarations(name):
    prob = PROBLEMS[name]
    r = np.random.default_rng(0)  # as baseline.py
    sd = float(np.std([prob.sample(r) for _ in range(40)]))
    return {
        "bounds": plan_for(prob.claim),
        "var=(2sd)^2": plan_for(prob.claim, variance=(2 * sd) ** 2),
    }


def main():
    out = {}
    for name in PROBLEMS:
        plans = declarations(name)
        # pilot: healthy replicates from an unrelated root seed
        pilot = batch_sampler(name, "healthy")([replicate_rng(999_999, i) for i in range(PILOT)])
        out[name] = {"pilot": pilot.tolist(), "runs": {}}
        for variant in ("healthy", "broken"):
            cache: dict = {}
            f = batch_sampler(name, variant)
            for decl, plan in plans.items():
                key = f"{variant}|{decl}"
                rows = []
                for t in range(TRIALS):
                    seed = 1000 + t
                    src = CachedSource(BatchSource(f, seed, fixed(64)), cache, name, seed)
                    res = run_single(src, plan)
                    c = res.claims[0]
                    vals = [float(cache[(name, seed, i)][0]) for i in range(c.n)]
                    rows.append(
                        {
                            "seed": seed,
                            "passed": c.passed,
                            "n": c.n,
                            "seq": c.sequential,
                            "values": vals,
                        }
                    )
                ns = [r["n"] for r in rows]
                print(
                    f"{name:16} {key:22} n_max={plan.n_max:6d} pass={np.mean([r['passed'] for r in rows]):.2f} "
                    f"N mean={np.mean(ns):6.1f} med={np.median(ns):5.0f} max={max(ns):4d}",
                    flush=True,
                )
                out[name]["runs"][key] = rows
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "streams.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
