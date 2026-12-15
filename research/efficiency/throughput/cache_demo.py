"""Caching replicates across CI runs, keyed by a fingerprint of the code under test.

Replicate i of a run with root seed s is a deterministic function of
(code, s, i), so a store keyed by ``(fingerprint, s, i)`` can stand in for
recomputing it.  The root seed is derived from the fingerprint (new code ->
new seed -> fresh randomness; same code -> same seed -> cache hits).

Simulated CI history for the moons accuracy claim (bounds only):

1. first run on the code: computes every replicate;
2. same code again: served entirely from the cache, identical verdict;
3. same code, a stricter claim (miss_prob 1e-3): reuses the cached
   replicates and computes only the extra ones;
4. a bug is introduced in a helper the fingerprint does not cover: the
   cache serves the healthy replicates and the broken code passes -- the
   failure mode of an incomplete fingerprint;
5. same bug with the helper's source in the fingerprint: recomputed, fails.

    uv run python research/efficiency/throughput/cache_demo.py   # ~10 s
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from baseline import plan_for  # noqa: E402
from batched import moons_batch  # noqa: E402
from engine import BatchSource, CachedSource, fingerprint, fixed, run_single  # noqa: E402
from problems import PROBLEMS  # noqa: E402

CONFIG = {"lr_variant": "healthy"}  # stands in for a helper module under test


def test_fn(rngs):  # the test function: trains and returns accuracies
    return moons_batch(rngs, CONFIG["lr_variant"]).final


def ci_run(label, cache, plan, fp_parts):
    fp = fingerprint(*fp_parts)
    seed = int(fp[:8], 16)  # root seed derived from the fingerprint
    src = CachedSource(BatchSource(test_fn, seed, fixed(8)), cache, fp, seed)
    res = run_single(src, plan)
    print(
        f"  {label:58} {'PASS' if res.passed else 'FAIL'} n={res.n:3d} "
        f"computed={res.computed:3d} cached={src.hits:3d} {res.seconds:6.3f}s"
    )


def main():
    claim = PROBLEMS["moons_mlp"].claim
    plan = plan_for(claim)
    strict = plan_for({**claim, "miss_prob": 1e-3})
    cache: dict = {}
    src_test = inspect.getsource(test_fn)
    env = (np.__version__, sys.version_info[:2])
    print("Simulated CI history (fingerprint = what the key covers):")
    ci_run("1. first run [test source + env]", cache, plan, (src_test, env))
    ci_run("2. unchanged code [test source + env]", cache, plan, (src_test, env))
    ci_run("3. stricter claim, miss_prob=1e-3", cache, strict, (src_test, env))
    CONFIG["lr_variant"] = "broken"  # the bug: lives outside the fingerprinted source
    ci_run("4. bug in a helper, key misses it [test source + env]", cache, plan, (src_test, env))
    ci_run(
        "5. bug, helper covered [test source + helper + env]",
        cache,
        plan,
        (src_test, repr(CONFIG), env),
    )


if __name__ == "__main__":
    main()
