"""Helpers shared by the experiment scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent))

from pytest_stochastic.runtime import run_test  # noqa: E402
from pytest_stochastic.selection import build_plan  # noqa: E402
from pytest_stochastic.validation import validate_and_build_config  # noqa: E402

COST = {"moons_mlp": 348.0, "linreg_sgd": 800.0, "metropolis_mean": 8000.0}


def plan_for(claim, **extra):
    c = dict(claim)
    c.update(extra)
    config = validate_and_build_config(
        expected=c["expected"],
        atol=c["atol"],
        rtol=0.0,
        failure_prob=c["failure_prob"],
        miss_prob=c["miss_prob"],
        bounds=c.get("bounds"),
        variance=c.get("variance"),
        sub_gaussian_param=None,
        symmetric=False,
        moment_bound=None,
        side=c["side"],
    )
    return build_plan(config, dict(config.declared_properties))


def run_framework(stream, plan, seed=0):
    """Run the unmodified framework on a precomputed stream of statistics."""
    it = iter(stream)

    def sample():
        return float(next(it))

    res = run_test(sample, plan, seed=seed)
    return res.passed, res.n


def load_pool(name):
    d = np.load(HERE / "pools" / f"{name}.npz")
    return {k: d[k] for k in d.files}


def trial_order(n_pool, trial, length):
    """Rows for one trial: a fresh random permutation of the pool (no repeats)."""
    rng = np.random.default_rng(10_000 + trial)
    idx = rng.permutation(n_pool)
    if length > n_pool:
        idx = np.concatenate([idx, rng.integers(0, n_pool, size=length - n_pool)])
    return idx[:length]
