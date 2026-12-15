"""Integration tests for the @stochastic_test and @distributional_test decorators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats

from pytest_stochastic import distributional_test, stochastic_test
from pytest_stochastic.decorator import DISTRIBUTIONAL_TEST_MARKER, STOCHASTIC_TEST_MARKER
from pytest_stochastic.types import (
    ConfigurationError,
    InvalidPropertyError,
    InvalidToleranceError,
    PropertyViolationError,
)


class TestDecoratorBasic:
    def test_fair_coin(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42)
        def test_coin(rng):
            return rng.random()

        # Should not raise
        test_coin()

    def test_zero_mean(self):
        @stochastic_test(expected=0.0, atol=0.1, bounds=(-1, 1), failure_prob=1e-6, seed=42)
        def test_zero(rng):
            return rng.uniform(-1, 1)

        test_zero()

    def test_deterministic_pass(self):
        @stochastic_test(expected=1.0, atol=0.01, bounds=(0.99, 1.01), failure_prob=1e-6)
        def test_const():
            return 1.0

        test_const()

    def test_deterministic_fail(self):
        @stochastic_test(expected=0.5, atol=0.01, bounds=(0.0, 1.01), failure_prob=1e-6)
        def test_const():
            return 1.0

        with pytest.raises(AssertionError, match="FAILED"):
            test_const()

    def test_expected_on_the_boundary_of_the_bounds(self):
        """expected == a means the claim is "always a"; a single other value
        refutes it, and all-a samples must still be able to pass."""

        @stochastic_test(expected=0.0, atol=0.05, bounds=(0.0, 1.0), side="less")
        def test_always_zero():
            return 0.0

        test_always_zero()
        assert test_always_zero._stochastic_result.stopped_early

        @stochastic_test(expected=0.0, atol=0.05, bounds=(0.0, 1.0), failure_prob=1e-6)
        def test_never_zero():
            return 0.5

        with pytest.raises(AssertionError, match="FAILED"):
            test_never_zero()
        assert test_never_zero._stochastic_result.n == 1


class TestDecoratorMetadata:
    def test_marker_attached(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
        def test_fn(rng):
            return rng.random()

        assert hasattr(test_fn, STOCHASTIC_TEST_MARKER)
        config = getattr(test_fn, STOCHASTIC_TEST_MARKER)
        assert config.expected == 0.5
        assert config.tol == 0.05

    def test_bound_info_attached(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
        def test_fn(rng):
            return rng.random()

        assert hasattr(test_fn, "_stochastic_bound")
        assert hasattr(test_fn, "_stochastic_n")
        assert test_fn._stochastic_n > 0
        assert test_fn._stochastic_plan.n_max == test_fn._stochastic_n
        assert test_fn._stochastic_plan.bound is test_fn._stochastic_bound

    def test_result_attached_after_run(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=3)
        def test_fn(rng):
            return rng.random()

        test_fn()
        result = test_fn._stochastic_result
        assert result.passed
        assert result.n <= result.n_max == test_fn._stochastic_n


class TestDecoratorValidation:
    def test_no_tolerance_raises(self):
        with pytest.raises(InvalidToleranceError):

            @stochastic_test(expected=0.5, bounds=(0, 1))
            def test_fn(rng):
                return rng.random()

    def test_no_properties_raises(self):
        with pytest.raises(InvalidPropertyError):

            @stochastic_test(expected=0.5, atol=0.05)
            def test_fn(rng):
                return rng.random()

    def test_invalid_bounds_raises(self):
        with pytest.raises(InvalidPropertyError):

            @stochastic_test(expected=0.5, atol=0.05, bounds=(1, 0))
            def test_fn(rng):
                return rng.random()

    def test_expected_outside_bounds_raises(self):
        with pytest.raises(InvalidPropertyError, match="outside the declared bounds"):

            @stochastic_test(expected=1.5, atol=0.05, bounds=(0, 1))
            def test_fn(rng):
                return rng.random()

    def test_invalid_miss_prob_raises(self):
        with pytest.raises(InvalidPropertyError, match="miss_prob"):

            @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), miss_prob=1.5)
            def test_fn(rng):
                return rng.random()


class TestRuntimeValidation:
    def test_sample_outside_bounds_raises(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=0)
        def test_fn(rng):
            return rng.random() + 0.5  # up to 1.5: violates the declaration

        with pytest.raises(PropertyViolationError, match="outside the declared bounds"):
            test_fn()

    def test_nan_sample_raises(self):
        @stochastic_test(expected=0.0, atol=0.1, sub_gaussian_param=1.0)
        def test_fn():
            return float("nan")

        with pytest.raises(ValueError, match="non-finite"):
            test_fn()

    def test_zero_dim_array_return_is_accepted(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=0)
        def test_fn(rng):
            return np.asarray(rng.random())  # 0-d array, as many ML metrics are

        test_fn()

    def test_array_return_is_rejected(self):
        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=0)
        def test_fn(rng):
            return rng.random(3)

        with pytest.raises(TypeError, match="numeric scalar"):
            test_fn()


class TestSequentialOption:
    def _make(self, **kwargs):
        calls = {"n": 0}

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=4, **kwargs)
        def test_fn(rng):
            calls["n"] += 1
            return rng.random()

        return test_fn, calls

    def test_sequential_is_the_default_and_saves_samples(self):
        test_fn, calls = self._make()
        test_fn()
        result = test_fn._stochastic_result
        assert result.stopped_early
        assert calls["n"] < test_fn._stochastic_n / 5

    def test_sequential_false_draws_the_fixed_sample_size(self):
        test_fn, calls = self._make(sequential=False)
        test_fn()
        result = test_fn._stochastic_result
        assert not result.stopped_early
        assert calls["n"] == result.n == test_fn._stochastic_n

    def test_sequential_false_matches_classical_hoeffding_or_better(self):
        import math

        test_fn, _ = self._make(sequential=False)
        hoeffding = math.ceil(math.log(2 / 1e-8) / (2 * 0.05**2))
        assert test_fn._stochastic_n <= hoeffding

    def test_miss_prob_default_and_override(self):
        default, _ = self._make()
        assert getattr(default, STOCHASTIC_TEST_MARKER).miss_prob == 1e-3
        loose_alpha, _ = self._make(failure_prob=0.01)
        assert getattr(loose_alpha, STOCHASTIC_TEST_MARKER).miss_prob == 0.01
        explicit, _ = self._make(miss_prob=1e-6)
        assert getattr(explicit, STOCHASTIC_TEST_MARKER).miss_prob == 1e-6

    def test_stricter_miss_prob_needs_more_samples(self):
        fast, _ = self._make(miss_prob=1e-2)
        slow, _ = self._make(miss_prob=1e-8)
        fast()
        slow()
        assert fast._stochastic_result.n < slow._stochastic_result.n


class TestSignaturePassThrough:
    def test_rng_is_hidden_from_pytest(self):
        import inspect

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
        def test_fn(rng):
            return rng.random()

        assert list(inspect.signature(test_fn).parameters) == []

    def test_other_parameters_are_exposed(self):
        import inspect

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
        def test_fn(self, data, rng, scale=1.0):
            return rng.random()

        assert list(inspect.signature(test_fn).parameters) == ["self", "data", "scale"]

    def test_arguments_reach_the_function(self):
        @stochastic_test(expected=2.5, atol=0.1, bounds=(2, 4), seed=1)
        def test_fn(offset, rng):
            return offset + rng.random()

        test_fn(2.0)
        test_fn(offset=2.0)
        with pytest.raises(AssertionError, match="FAILED"):
            test_fn(2.3)

    def test_distributional_test_passes_arguments_through(self):
        import inspect

        @distributional_test(reference=stats.norm(3, 1), n_samples=500, seed=1)
        def test_fn(loc, rng):
            return rng.normal(loc, 1)

        assert list(inspect.signature(test_fn).parameters) == ["loc"]
        test_fn(3.0)
        with pytest.raises(AssertionError, match="FAILED"):
            test_fn(0.0)


class TestDecoratorSides:
    def test_one_sided_greater(self):
        @stochastic_test(
            expected=0.5,
            atol=0.1,
            bounds=(0, 1),
            side="greater",
            failure_prob=1e-6,
            seed=42,
        )
        def test_fn(rng):
            return rng.random()

        test_fn()

    def test_one_sided_less(self):
        @stochastic_test(
            expected=0.5,
            atol=0.1,
            bounds=(0, 1),
            side="less",
            failure_prob=1e-6,
            seed=42,
        )
        def test_fn(rng):
            return rng.random()

        test_fn()


class TestDecoratorWithVariance:
    def test_variance_aware_bound_selected_with_low_variance(self):
        @stochastic_test(
            expected=0.5,
            atol=0.05,
            bounds=(0, 1),
            variance=0.01,
            failure_prob=1e-6,
            seed=42,
        )
        def test_fn(rng):
            return 0.5 + 0.1 * float(np.clip(rng.standard_normal(), -5, 5))

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42)
        def test_bounds_only(rng):
            return rng.random()

        assert test_fn._stochastic_bound.name in {"catoni", "bernstein"}
        assert test_fn._stochastic_n < test_bounds_only._stochastic_n / 5
        test_fn()

    def test_heavy_tailed_moment_bound(self):
        @stochastic_test(
            expected=0.0,
            atol=1.0,
            moment_bound=(1.5, 1.9 / (1.9 - 1.5)),
            failure_prob=1e-4,
            seed=42,
        )
        def test_fn(rng):
            # Symmetric Pareto(1.9): infinite variance, finite 1.5th moment.
            return (rng.pareto(1.9) + 1.0) * rng.choice([-1.0, 1.0])

        test_fn()
        assert test_fn._stochastic_result.stopped_early

    def test_with_variance_only(self):
        @stochastic_test(
            expected=0.0,
            atol=0.2,
            variance=1.0,
            failure_prob=1e-4,
            seed=42,
        )
        def test_fn(rng):
            return rng.normal(0.0, 1.0)

        test_fn()


class TestDecoratorReproducibility:
    def test_fixed_seed_deterministic(self):
        results = []
        for _ in range(3):

            @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=12345)
            def test_fn(rng):
                return rng.random()

            try:
                test_fn()
                results.append("pass")
            except AssertionError:
                results.append("fail")

        # All runs with the same seed should produce the same result
        assert len(set(results)) == 1


class TestDistributionalTestBasic:
    def test_normal_ks_pass(self):
        @distributional_test(
            reference=stats.norm(0, 1),
            test="ks",
            significance=1e-6,
            n_samples=1000,
            seed=42,
        )
        def test_fn(rng):
            return rng.normal(0, 1)

        test_fn()

    def test_normal_ks_fail(self):
        @distributional_test(
            reference=stats.norm(0, 1),
            test="ks",
            significance=0.05,
            n_samples=1000,
            seed=42,
        )
        def test_fn(rng):
            return rng.normal(5, 1)  # Wrong mean

        with pytest.raises(AssertionError, match="FAILED"):
            test_fn()

    def test_chi2_pass(self):
        @distributional_test(
            reference=stats.uniform(0, 1),
            test="chi2",
            significance=1e-6,
            n_samples=5000,
            seed=42,
        )
        def test_fn(rng):
            return rng.random()

        test_fn()

    def test_anderson_pass(self):
        @distributional_test(
            reference=stats.norm(0, 1),
            test="anderson",
            significance=0.01,
            n_samples=500,
            seed=42,
        )
        def test_fn(rng):
            return rng.normal(0, 1)

        test_fn()

    def test_anderson_fail_wrong_distribution(self):
        @distributional_test(
            reference=stats.norm(0, 1),
            test="anderson",
            significance=0.001,
            n_samples=500,
            seed=42,
        )
        def test_fn(rng):
            return rng.normal(3, 1)  # grossly wrong mean

        with pytest.raises(AssertionError, match="FAILED"):
            test_fn()


class TestDistributionalTestMetadata:
    def test_marker_attached(self):
        @distributional_test(
            reference=stats.norm(0, 1),
            test="ks",
            n_samples=100,
        )
        def test_fn(rng):
            return rng.normal(0, 1)

        assert hasattr(test_fn, DISTRIBUTIONAL_TEST_MARKER)
        meta = getattr(test_fn, DISTRIBUTIONAL_TEST_MARKER)
        assert meta["test"] == "ks"
        assert meta["n_samples"] == 100


class TestDistributionalTestValidation:
    def test_invalid_test_type_raises(self):
        with pytest.raises(ConfigurationError, match="Unknown distributional test"):

            @distributional_test(
                reference=stats.norm(0, 1),
                test="invalid",
            )
            def test_fn(rng):
                return rng.normal(0, 1)

    def test_invalid_significance_raises(self):
        with pytest.raises(ConfigurationError, match="significance"):

            @distributional_test(
                reference=stats.norm(0, 1),
                significance=0.0,
            )
            def test_fn(rng):
                return rng.normal(0, 1)

    def test_invalid_n_samples_raises(self):
        with pytest.raises(ConfigurationError, match="n_samples"):

            @distributional_test(
                reference=stats.norm(0, 1),
                n_samples=0,
            )
            def test_fn(rng):
                return rng.normal(0, 1)

    def test_invalid_reference_raises(self):
        with pytest.raises(ConfigurationError, match="reference"):

            @distributional_test(
                reference="not a distribution",
            )
            def test_fn(rng):
                return rng.normal(0, 1)

    @pytest.mark.parametrize("significance", [1e-6, 1e-4, 0.25, 0.3])
    def test_anderson_significance_outside_scipy_range_raises(self, significance):
        """scipy's anderson_ksamp caps p-values to [0.001, 0.25]; outside
        that range the test could never fail (or would always fail), so the
        decorator must reject it loudly."""
        with pytest.raises(ConfigurationError, match="anderson"):

            @distributional_test(
                reference=stats.norm(0, 1),
                test="anderson",
                significance=significance,
            )
            def test_fn(rng):
                return rng.normal(0, 1)


class TestTunedVarianceMatching:
    """Unit tests for the .stochastic.toml key-matching logic."""

    def _with_tuned(self, monkeypatch, tuned):
        import pytest_stochastic.decorator as dec

        monkeypatch.setattr(dec, "_tuned_params_cache", tuned)

    def test_exact_module_qualname_match(self, monkeypatch):
        from pytest_stochastic.decorator import _tuned_variance_for

        def fn():
            return 0.0

        key = f"{fn.__module__}.{fn.__qualname__}"
        self._with_tuned(monkeypatch, {key: {"variance": 0.5}})
        assert _tuned_variance_for(fn) == 0.5

    def test_legacy_nodeid_key_with_py_segment_matches(self, monkeypatch):
        from pytest_stochastic.decorator import _normalize_test_key

        # Legacy keys were nodeid-derived: "tests.test_mod.py.test_fn"
        assert _normalize_test_key("tests.test_mod.py.test_fn") == "tests.test_mod.test_fn"

    def test_same_name_other_module_does_not_match(self, monkeypatch):
        from pytest_stochastic.decorator import _tuned_variance_for

        def fn():
            return 0.0

        # Two entries share fn's bare name but live in other modules: the
        # bare-name fallback must refuse the ambiguous match.
        self._with_tuned(
            monkeypatch,
            {
                f"other.module_a.{fn.__qualname__}": {"variance": 0.5},
                f"other.module_b.{fn.__qualname__}": {"variance": 0.7},
            },
        )
        assert _tuned_variance_for(fn) is None

    def test_unique_bare_name_fallback_matches(self, monkeypatch):
        from pytest_stochastic.decorator import _tuned_variance_for

        def fn():
            return 0.0

        self._with_tuned(monkeypatch, {f"other.module_a.{fn.__qualname__}": {"variance": 0.5}})
        assert _tuned_variance_for(fn) == 0.5

    def _decorate_with_entry(self, monkeypatch, entry, **decorator_kwargs):
        import pytest_stochastic.decorator as dec

        def sampler(rng):
            return rng.random()

        key = f"{sampler.__module__}.{sampler.__qualname__}"
        monkeypatch.setattr(dec, "_tuned_params_cache", {key: entry})
        kwargs: dict[str, Any] = {"expected": 0.5, "atol": 0.1, "bounds": (0, 1), "seed": 1}
        kwargs.update(decorator_kwargs)
        return stochastic_test(**kwargs)(sampler)

    def test_rigorous_tuned_variance_is_used(self, monkeypatch):
        decorated = self._decorate_with_entry(
            monkeypatch, {"variance": 0.09, "method": "maurer_pontil", "bounds": [0.0, 1.0]}
        )
        assert decorated._stochastic_plan.properties["variance_tuned"] == 0.09
        decorated()

    def test_gaussian_approximation_variance_is_not_trusted(self, monkeypatch):
        """The chi-squared UCB is exact only for Gaussian data, so it must
        never feed a bound that promises a distribution-free guarantee."""
        with pytest.warns(UserWarning, match="distribution-free"):
            decorated = self._decorate_with_entry(
                monkeypatch, {"variance": 0.09, "method": "chi2_gaussian_approx"}
            )
        assert "variance_tuned" not in decorated._stochastic_plan.properties

    def test_tuned_variance_ignored_when_bounds_changed(self, monkeypatch):
        with pytest.warns(UserWarning, match="bounds changed"):
            decorated = self._decorate_with_entry(
                monkeypatch, {"variance": 0.09, "method": "maurer_pontil", "bounds": [0.0, 2.0]}
            )
        assert "variance_tuned" not in decorated._stochastic_plan.properties

    def test_tuned_variance_ignored_without_declared_bounds(self, monkeypatch):
        decorated = self._decorate_with_entry(
            monkeypatch,
            {"variance": 1e-6, "method": "maurer_pontil"},
            bounds=None,
            sub_gaussian_param=0.5,
        )
        assert "variance_tuned" not in decorated._stochastic_plan.properties

    def test_non_finite_variance_is_ignored(self, monkeypatch):
        from pytest_stochastic.decorator import _tuned_variance_for

        def fn():
            return 0.0

        key = f"{fn.__module__}.{fn.__qualname__}"
        self._with_tuned(monkeypatch, {key: {"variance": float("inf")}})
        assert _tuned_variance_for(fn) is None

    def test_inf_tuned_variance_does_not_break_decoration(self, monkeypatch):
        """A degenerate tune run (variance=inf) must not crash bound
        selection with an OverflowError at import time."""
        import pytest_stochastic.decorator as dec

        def sampler(rng):
            return rng.random()

        key = f"{sampler.__module__}.{sampler.__qualname__}"
        monkeypatch.setattr(dec, "_tuned_params_cache", {key: {"variance": float("inf")}})

        decorated = stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=1)(sampler)
        assert decorated._stochastic_bound.name != "bernstein_tuned"


class TestDistributionalTestReproducibility:
    def test_fixed_seed_deterministic(self):
        results = []
        for _ in range(3):

            @distributional_test(
                reference=stats.norm(0, 1),
                test="ks",
                significance=1e-6,
                n_samples=500,
                seed=12345,
            )
            def test_fn(rng):
                return rng.normal(0, 1)

            try:
                test_fn()
                results.append("pass")
            except AssertionError:
                results.append("fail")

        assert len(set(results)) == 1
