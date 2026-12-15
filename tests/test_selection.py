"""Unit tests for bound selection engine."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pytest_stochastic.bounds import _bernstein_n, _hoeffding_n
from pytest_stochastic.selection import build_plan, select_bound
from pytest_stochastic.types import NoApplicableBoundError, TestConfig


class TestSelectBound:
    def test_selects_hoeffding_with_bounds_only(self):
        bound, n = select_bound({"bounds": (0.0, 1.0)}, 0.1, 0.01)
        # With just bounds, hoeffding or maurer_pontil should be selected
        assert bound.name in {"hoeffding", "maurer_pontil"}
        assert n > 0

    def test_selects_variance_aware_bound_with_bounds_and_variance(self):
        props = {"bounds": (0.0, 1.0), "variance": 0.01}
        bound, n = select_bound(props, 0.1, 0.01)
        # With a small variance the variance-aware bounds dominate Hoeffding;
        # Catoni avoids Bernstein's range term and wins here.
        assert bound.name == "catoni"
        assert n < _bernstein_n(0.1, 0.01, **props) < _hoeffding_n(0.1, 0.01, **props)

    def test_raises_with_no_properties(self):
        with pytest.raises(NoApplicableBoundError):
            select_bound({}, 0.1, 0.01)

    def test_returns_positive_n(self):
        _, n = select_bound({"bounds": (0.0, 1.0)}, 0.1, 0.01)
        assert n >= 1

    def test_more_properties_fewer_samples(self):
        _, n_bounds = select_bound({"bounds": (0.0, 1.0)}, 0.05, 1e-6)
        _, n_bounds_var = select_bound({"bounds": (0.0, 1.0), "variance": 0.05}, 0.05, 1e-6)
        assert n_bounds_var < n_bounds

    def test_one_sided_fewer_samples_than_two_sided(self):
        _, n_two = select_bound({"bounds": (0.0, 1.0)}, 0.1, 0.01, side="two-sided")
        _, n_one = select_bound({"bounds": (0.0, 1.0)}, 0.1, 0.01, side="greater")
        # One-sided uses ln(1/delta) instead of ln(2/delta), plus Bentkus
        assert n_one < n_two

    def test_one_sided_fewer_samples_sub_gaussian(self):
        _, n_two = select_bound({"sub_gaussian_param": 0.5}, 0.1, 0.01, side="two-sided")
        _, n_one = select_bound({"sub_gaussian_param": 0.5}, 0.1, 0.01, side="greater")
        assert n_one < n_two

    def test_sub_gaussian_with_param(self):
        bound, n = select_bound({"sub_gaussian_param": 0.5}, 0.1, 0.01)
        assert bound.name == "sub_gaussian"
        assert n > 0

    def test_variance_only(self):
        bound, n = select_bound({"variance": 1.0}, 0.1, 1e-6)
        # A declared variance is a second-moment bound: Catoni's M-estimator
        # applies and needs far fewer samples than median-of-means.
        assert bound.name == "catoni"
        assert n > 0

    def test_anderson_selected_for_symmetric_off_center(self):
        bound, _ = select_bound({"bounds": (0.0, 1.0), "symmetric": True}, 0.1, 0.01, expected=0.2)
        # Off-center expected shrinks the symmetric support, so anderson wins
        assert bound.name == "anderson"

    def test_symmetric_centered_gains_nothing_from_symmetry(self):
        bound, _ = select_bound({"bounds": (0.0, 1.0), "symmetric": True}, 0.1, 0.01, expected=0.5)
        # Centered expected: the reduced support is the full range, so the
        # symmetric bound cannot beat the general bounded ones.
        assert bound.name != "anderson"

    def test_mean_aware_bound_selected_near_the_edge(self):
        bound, n = select_bound({"bounds": (0.0, 1.0)}, 0.02, 1e-8, side="greater", expected=0.97)
        assert bound.name in {"chernoff_kl", "bentkus"}
        assert n < _hoeffding_n(0.02, 1e-8, bounds=(0.0, 1.0), side="greater") / 4

    def test_miss_prob_is_forwarded(self):
        _, n_loose = select_bound({"sub_gaussian_param": 1.0}, 0.1, 1e-2)
        _, n_strict = select_bound({"sub_gaussian_param": 1.0}, 0.1, 1e-2, miss_prob=1e-8)
        assert n_strict > n_loose


def _config(**overrides) -> TestConfig:
    base: dict[str, Any] = {
        "expected": 0.5,
        "tol": 0.05,
        "failure_prob": 1e-6,
        "side": "two-sided",
        "bounds": (0.0, 1.0),
        "miss_prob": 1e-3,
    }
    base.update(overrides)
    return TestConfig(**base)


class TestBuildPlan:
    def test_sequential_budgets_sum_to_the_declared_ones(self):
        for side, k in (("two-sided", 2), ("greater", 1)):
            config = _config(side=side)
            plan = build_plan(config)
            alpha_fixed = plan.fixed_config.failure_prob
            beta_fixed = plan.fixed_config.miss_prob
            assert beta_fixed is not None and config.miss_prob is not None
            assert plan.alpha_seq + alpha_fixed == pytest.approx(config.failure_prob)
            assert plan.beta_seq + beta_fixed == pytest.approx(config.miss_prob)
            # The fixed rule's false-pass probability is its per-tail budget.
            assert beta_fixed <= alpha_fixed / k
            assert plan.log_term == pytest.approx(math.log(1 / beta_fixed))

    def test_non_sequential_matches_classical_sample_size(self):
        config = _config()
        plan = build_plan(config, sequential=False)
        _, n = select_bound(
            dict(config.declared_properties), config.tol, config.failure_prob, expected=0.5
        )
        assert plan.n_max == n
        assert plan.alpha_seq == plan.beta_seq == 0.0
        assert plan.fixed_config.failure_prob == config.failure_prob

    def test_sequential_cap_is_only_slightly_larger(self):
        config = _config(failure_prob=1e-8)
        n_seq = build_plan(config).n_max
        n_fixed = build_plan(config, sequential=False).n_max
        assert n_fixed < n_seq <= 1.05 * n_fixed

    def test_strict_miss_prob_enlarges_the_fixed_stage(self):
        loose = build_plan(_config(failure_prob=1e-2, miss_prob=1e-2), sequential=False)
        strict = build_plan(_config(failure_prob=1e-2, miss_prob=1e-9), sequential=False)
        assert strict.n_max > loose.n_max
        assert strict.fixed_config.miss_prob == 1e-9

    def test_missing_miss_prob_defaults_to_failure_prob(self):
        plan = build_plan(_config(miss_prob=None))
        beta_fixed = plan.fixed_config.miss_prob
        assert beta_fixed is not None
        assert plan.beta_seq + beta_fixed == pytest.approx(1e-6)

    def test_properties_default_to_declared(self):
        plan = build_plan(_config(variance=0.05))
        assert plan.properties == {"bounds": (0.0, 1.0), "variance": 0.05}
