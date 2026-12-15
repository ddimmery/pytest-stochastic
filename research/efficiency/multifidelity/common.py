"""Shared helpers: bank-resampled samplers and the baseline on the same bank."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from bank import load  # noqa: E402
from problems import PROBLEMS  # noqa: E402

from pytest_stochastic.runtime import run_test  # noqa: E402
from pytest_stochastic.selection import build_plan  # noqa: E402
from pytest_stochastic.validation import validate_and_build_config  # noqa: E402

BANK = load()


def metric(name, variant, shift=0.0):
    return BANK[f"{name}/{variant}/metric"] + shift


def costs(name):
    return BANK[f"{name}/cost"].astype(float)


def level_sampler(M, ks):
    """draw(k, rng) for levels at checkpoint indices ks (last = full run)."""

    def draw(k, rng):
        row = M[rng.integers(len(M))]
        if k == 0:
            return float(row[ks[0]])
        return float(row[ks[k]] - row[ks[k - 1]])

    return draw


def plan_for(claim, **extra):
    c = dict(claim)
    c.update(extra)
    config = validate_and_build_config(
        expected=c["expected"], atol=c["atol"], failure_prob=c["failure_prob"],
        miss_prob=c["miss_prob"], bounds=c.get("bounds"), variance=c.get("variance"),
        side=c["side"],
    )
    return build_plan(config, dict(config.declared_properties))


def baseline(name, variant, trials, variance=None, shift=0.0, claim=None, seed0=0):
    """Unmodified run_test on full runs resampled from the bank.
    Returns (mean runs, pass rate, runs array)."""
    prob = PROBLEMS[name]
    claim = prob.claim if claim is None else claim
    plan = plan_for(claim, **({"variance": variance} if variance else {}))
    f = metric(name, variant, shift)[:, -1]
    ns, passes = [], 0
    for t in range(trials):
        res = run_test(lambda rng: float(f[rng.integers(len(f))]), plan, seed=seed0 + t)
        ns.append(res.n)
        passes += res.passed
    return float(np.mean(ns)), passes / trials, np.array(ns)
