"""How many samples does a stochastic test use?

Compares, for a range of typical tests,

* the classical fixed sample size (Hoeffding, Bernstein, sub-Gaussian or
  median-of-means -- what a fixed-n test of the same claim draws every time),
* the worst case ``n_max`` of the test as planned by pytest-stochastic, and
* the number of samples actually drawn with early stopping, averaged over
  repeated runs: at the default ``miss_prob`` and at ``miss_prob ==
  failure_prob`` (i.e. with both error guarantees at 1e-8).

Run with::

    uv run python benchmarks/sample_counts.py [--trials 100]

Every scenario is a test whose claim is true, so all runs must pass; the
script asserts that they do.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pytest_stochastic.runtime import run_test
from pytest_stochastic.selection import build_plan
from pytest_stochastic.validation import validate_and_build_config

DELTA = 1e-8


def hoeffding(width: float, tol: float, sides: int = 2) -> int:
    return math.ceil(width**2 * math.log(sides / DELTA) / (2 * tol**2))


def bernstein(variance: float, width: float, tol: float) -> int:
    log_term = math.log(2 / DELTA)
    return math.ceil(2 * variance * log_term / tol**2 + 2 * width * log_term / (3 * tol))


def sub_gaussian(sigma: float, tol: float) -> int:
    return math.ceil(2 * sigma**2 * math.log(2 / DELTA) / tol**2)


def median_of_means(variance: float, tol: float) -> int:
    return math.ceil(8 * math.log(2 / DELTA)) * math.ceil(4 * variance / tol**2)


@dataclass
class Scenario:
    name: str
    sampler: Callable[[np.random.Generator], float]
    classical: int
    classical_name: str
    config: dict[str, Any] = field(default_factory=dict)


def _clipped_normal(mean: float, sd: float, lo: float, hi: float):
    def draw(rng: np.random.Generator) -> float:
        return float(np.clip(rng.normal(mean, sd), lo, hi))

    return draw


def _student_t3(rng: np.random.Generator) -> float:
    return float(rng.standard_t(3)) / math.sqrt(3.0)  # unit variance


# OLS slope of the documentation's worked example: range 8.91, s.d. 0.17.
OLS_BOUNDS = (-2.4554, 6.4554)
OLS_SD = 0.1692

SCENARIOS = [
    Scenario(
        "Uniform(0,1) mean, tol 0.05",
        lambda rng: rng.random(),
        hoeffding(1.0, 0.05),
        "Hoeffding",
        {"expected": 0.5, "atol": 0.05, "bounds": (0, 1)},
    ),
    Scenario(
        "Bernoulli(0.5) mean, tol 0.05 (worst-case variance)",
        lambda rng: float(rng.random() < 0.5),
        hoeffding(1.0, 0.05),
        "Hoeffding",
        {"expected": 0.5, "atol": 0.05, "bounds": (0, 1)},
    ),
    Scenario(
        "Low-noise statistic in [0,1] (s.d. 0.02), tol 0.05",
        _clipped_normal(0.5, 0.02, 0.0, 1.0),
        hoeffding(1.0, 0.05),
        "Hoeffding",
        {"expected": 0.5, "atol": 0.05, "bounds": (0, 1)},
    ),
    Scenario(
        "Per-example accuracy 0.96 >= 0.90, tol 0.03",
        lambda rng: float(rng.random() < 0.96),
        hoeffding(1.0, 0.03, sides=1),
        "Hoeffding",
        {"expected": 0.9, "atol": 0.03, "bounds": (0, 1), "side": "greater"},
    ),
    Scenario(
        "Training-run accuracy 0.95 +/- 0.016 >= 0.90, tol 0.03",
        _clipped_normal(0.948, 0.016, 0.0, 1.0),
        hoeffding(1.0, 0.03, sides=1),
        "Hoeffding",
        {"expected": 0.9, "atol": 0.03, "bounds": (0, 1), "side": "greater"},
    ),
    Scenario(
        "  ... with variance <= 0.05^2 declared",
        _clipped_normal(0.948, 0.016, 0.0, 1.0),
        bernstein(0.05**2, 1.0, 0.03),
        "Bernstein",
        {
            "expected": 0.9,
            "atol": 0.03,
            "bounds": (0, 1),
            "variance": 0.05**2,
            "side": "greater",
        },
    ),
    Scenario(
        "OLS slope, bounds only, tol 0.1",
        _clipped_normal(2.0, OLS_SD, *OLS_BOUNDS),
        hoeffding(OLS_BOUNDS[1] - OLS_BOUNDS[0], 0.1),
        "Hoeffding",
        {"expected": 2.0, "atol": 0.1, "bounds": OLS_BOUNDS},
    ),
    Scenario(
        "OLS slope, bounds + variance, tol 0.1",
        _clipped_normal(2.0, OLS_SD, *OLS_BOUNDS),
        bernstein(0.0287, OLS_BOUNDS[1] - OLS_BOUNDS[0], 0.1),
        "Bernstein",
        {"expected": 2.0, "atol": 0.1, "bounds": OLS_BOUNDS, "variance": 0.0287},
    ),
    Scenario(
        "OLS slope, sub-Gaussian 0.1715, tol 0.1",
        lambda rng: 2.0 + OLS_SD * rng.standard_normal(),
        sub_gaussian(0.1715, 0.1),
        "sub-Gaussian",
        {"expected": 2.0, "atol": 0.1, "sub_gaussian_param": 0.1715},
    ),
    Scenario(
        "N(0,1), sub-Gaussian 1 (exact), tol 0.1",
        lambda rng: rng.standard_normal(),
        sub_gaussian(1.0, 0.1),
        "sub-Gaussian",
        {"expected": 0.0, "atol": 0.1, "sub_gaussian_param": 1.0},
    ),
    Scenario(
        "N(0,1), variance 1 only, tol 0.1",
        lambda rng: rng.standard_normal(),
        median_of_means(1.0, 0.1),
        "median-of-means",
        {"expected": 0.0, "atol": 0.1, "variance": 1.0},
    ),
    Scenario(
        "Student-t(3), variance 1 only, tol 0.1",
        _student_t3,
        median_of_means(1.0, 0.1),
        "median-of-means",
        {"expected": 0.0, "atol": 0.1, "variance": 1.0},
    ),
]


def _mean_samples(scenario: Scenario, trials: int, **overrides: Any) -> tuple[float, int, float]:
    config = validate_and_build_config(failure_prob=DELTA, **{**scenario.config, **overrides})
    plan = build_plan(config)
    started = time.perf_counter()
    results = [run_test(scenario.sampler, plan, seed=seed) for seed in range(trials)]
    elapsed = (time.perf_counter() - started) / trials
    assert all(r.passed for r in results), f"{scenario.name}: a run failed"
    return float(np.mean([r.n for r in results])), plan.n_max, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="How many samples does a stochastic test use?")
    parser.add_argument("--trials", type=int, default=100, help="runs per scenario")
    args = parser.parse_args()

    header = (
        f"{'scenario':<52} {'classical fixed n':>26} {'n_max':>7} "
        f"{'default':>9} {'':>7} {'miss=1e-8':>9} {'':>7}"
    )
    print(
        f"failure_prob = {DELTA:g}; early-stopping columns are mean samples used "
        f"over {args.trials} runs (and the reduction vs. the classical fixed n)\n"
    )
    print(header)
    print("-" * len(header))
    for scenario in SCENARIOS:
        default_n, n_max, _ = _mean_samples(scenario, args.trials)
        strict_n, _, _ = _mean_samples(scenario, args.trials, miss_prob=DELTA)
        classical = f"{scenario.classical:,} ({scenario.classical_name})"
        print(
            f"{scenario.name:<52} {classical:>26} {n_max:>7,} "
            f"{default_n:>9,.0f} {scenario.classical / default_n:>6.0f}x "
            f"{strict_n:>9,.0f} {scenario.classical / strict_n:>6.1f}x"
        )


if __name__ == "__main__":
    main()
