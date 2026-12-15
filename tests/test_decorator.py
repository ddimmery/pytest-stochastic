"""Integration tests for the @stochastic_test and @distributional_test decorators."""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import numpy as np
import pytest
from scipy import stats

from pytest_stochastic import distributional_test, stochastic_test
from pytest_stochastic.decorator import (
    DISTRIBUTIONAL_TEST_MARKER,
    STOCHASTIC_TEST_MARKER,
    apply_tuned_variance,
)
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
        """expected == a means the claim is "always a"; all-a samples must be
        able to pass, and clearly different ones fail quickly."""

        @stochastic_test(expected=0.0, atol=0.05, bounds=(0.0, 1.0), side="less")
        def test_always_zero():
            return 0.0

        test_always_zero()
        assert test_always_zero._stochastic_result.stopped_early

        @stochastic_test(expected=0.0, atol=0.05, bounds=(0.0, 1.0), failure_prob=1e-6)
        def test_never_zero():
            return 0.5

        # One sample would disprove "always 0", but a failure needs evidence
        # that the mean is beyond the tolerance: a few samples, not one.
        with pytest.raises(AssertionError, match="FAILED"):
            test_never_zero()
        assert 1 < test_never_zero._stochastic_result.n < 20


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


class TestTunedVariance:
    """When a variance from .stochastic.toml may size a test.

    A decorated function can be collected as several tests (parametrized,
    inherited, ...), each with its own distribution.  The tuned variance is
    therefore applied only once the collected tests ("variants") are known,
    and only if every one of them was profiled.
    """

    VARIANT = "tests/test_mod.py::test_fn"
    GOOD: ClassVar[dict[str, Any]] = {
        "variance": 0.09,
        "method": "maurer_pontil",
        "bounds": [0.0, 1.0],
        "variants": {"tests/test_mod.py::test_fn": 0.09},
    }

    def _decorate(self, monkeypatch, entry, key=None, **decorator_kwargs):
        import pytest_stochastic.decorator as dec

        def sampler(rng):
            return rng.random()

        if key is None:
            key = f"{sampler.__module__}.{sampler.__qualname__}"
        monkeypatch.setattr(dec, "_tuned_params_cache", {key: entry})
        kwargs: dict[str, Any] = {"expected": 0.5, "atol": 0.1, "bounds": (0, 1), "seed": 1}
        kwargs.update(decorator_kwargs)
        return stochastic_test(**kwargs)(sampler)

    def test_not_used_until_the_collected_tests_are_known(self, monkeypatch):
        decorated = self._decorate(monkeypatch, self.GOOD)
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            decorated()

    def test_used_when_every_collected_test_was_profiled(self, monkeypatch):
        decorated = self._decorate(monkeypatch, self.GOOD)
        base_n = decorated._stochastic_n
        apply_tuned_variance(decorated, [self.VARIANT])
        assert decorated._stochastic_plan.properties["variance_tuned"] == 0.09
        assert decorated._stochastic_n < base_n
        assert decorated._stochastic_bound is decorated._stochastic_plan.bound
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            decorated()
        assert decorated._stochastic_result.n_max == decorated._stochastic_n

    def test_largest_variance_over_the_collected_tests_is_used(self, monkeypatch):
        entry = dict(self.GOOD, variants={"t.py::test_fn[a]": 0.01, "t.py::test_fn[b]": 0.2})
        decorated = self._decorate(monkeypatch, entry)
        apply_tuned_variance(decorated, ["t.py::test_fn[a]", "t.py::test_fn[b]"])
        assert decorated._stochastic_plan.properties["variance_tuned"] == 0.2

    def test_only_the_collected_tests_count(self, monkeypatch):
        """A profile of a test that is not collected (e.g. a parametrization
        that was since removed) must not inflate the others."""
        entry = dict(self.GOOD, variants={"t.py::test_fn[a]": 0.01, "t.py::test_fn[b]": 0.2})
        decorated = self._decorate(monkeypatch, entry)
        apply_tuned_variance(decorated, ["t.py::test_fn[a]"])
        assert decorated._stochastic_plan.properties["variance_tuned"] == 0.01

    def test_unprofiled_variant_disables_the_tuned_variance(self, monkeypatch):
        """One parametrization without a profile: its variance is unknown,
        so nothing may be assumed for the function."""
        entry = dict(self.GOOD, variants={"t.py::test_fn[a]": 0.01})
        decorated = self._decorate(monkeypatch, entry)
        apply_tuned_variance(decorated, ["t.py::test_fn[a]", "t.py::test_fn[b]"])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        assert decorated._stochastic_plan is decorated._stochastic_base_plan
        with pytest.warns(UserWarning, match=r"test_fn\[b\] has not been profiled"):
            decorated()

    def test_variants_accumulate_over_calls(self, monkeypatch):
        entry = dict(self.GOOD, variants={"t.py::test_fn[a]": 0.01, "t.py::test_fn[b]": 0.2})
        decorated = self._decorate(monkeypatch, entry)
        apply_tuned_variance(decorated, ["t.py::test_fn[b]"])
        apply_tuned_variance(decorated, ["t.py::test_fn[a]"])
        assert decorated._stochastic_plan.properties["variance_tuned"] == 0.2
        apply_tuned_variance(decorated, ["t.py::test_fn[c]"])
        assert "variance_tuned" not in decorated._stochastic_plan.properties

    def test_entry_without_variants_is_not_trusted(self, monkeypatch):
        """Files written before per-test profiles existed cannot say which
        tests they cover."""
        entry = {"variance": 0.09, "method": "maurer_pontil", "bounds": [0.0, 1.0]}
        decorated = self._decorate(monkeypatch, entry)
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with pytest.warns(UserWarning, match="which tests were profiled"):
            decorated()

    def test_gaussian_approximation_variance_is_not_trusted(self, monkeypatch):
        """The chi-squared UCB is exact only for Gaussian data, so it must
        never feed a bound that promises a distribution-free guarantee."""
        decorated = self._decorate(monkeypatch, dict(self.GOOD, method="chi2_gaussian_approx"))
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with pytest.warns(UserWarning, match="distribution-free"):
            decorated()

    def test_ignored_when_bounds_changed(self, monkeypatch):
        decorated = self._decorate(monkeypatch, dict(self.GOOD, bounds=[0.0, 2.0]))
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with pytest.warns(UserWarning, match="bounds changed"):
            decorated()

    def test_ignored_when_the_entry_records_no_bounds(self, monkeypatch):
        """Without the bounds the profile was made under, there is no way to
        tell whether it still applies."""
        entry = {k: v for k, v in self.GOOD.items() if k != "bounds"}
        decorated = self._decorate(monkeypatch, entry)
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with pytest.warns(UserWarning, match="bounds changed"):
            decorated()

    def test_ignored_without_declared_bounds(self, monkeypatch):
        decorated = self._decorate(
            monkeypatch,
            dict(self.GOOD, variants={self.VARIANT: 1e-6}),
            bounds=None,
            sub_gaussian_param=0.5,
        )
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # nothing to warn about either
            decorated()

    @pytest.mark.parametrize("value", [float("inf"), float("nan"), 0.0, -1.0, "0.09", True])
    def test_unusable_variance_is_ignored(self, monkeypatch, value):
        """A degenerate tune run must neither be trusted nor crash sizing."""
        decorated = self._decorate(monkeypatch, dict(self.GOOD, variants={self.VARIANT: value}))
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        assert decorated._stochastic_bound.name != "bernstein_tuned"

    def test_same_name_in_another_module_does_not_match(self, monkeypatch):
        """Only the exact module.qualname key counts: a same-named test
        elsewhere has a different distribution."""
        decorated = self._decorate(monkeypatch, self.GOOD, key="other.module.sampler")
        apply_tuned_variance(decorated, [self.VARIANT])
        assert "variance_tuned" not in decorated._stochastic_plan.properties
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            decorated()


class TestStaleResult:
    """The result attribute describes the latest call only."""

    def test_stochastic_result_is_cleared_when_a_call_raises(self):
        state = {"broken": False}

        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=1)
        def test_fn(rng):
            if state["broken"]:
                raise ValueError("boom")
            return rng.random()

        assert test_fn._stochastic_result is None
        test_fn()
        assert test_fn._stochastic_result.passed
        state["broken"] = True
        with pytest.raises(RuntimeError, match="boom"):
            test_fn()
        assert test_fn._stochastic_result is None

    def test_distributional_result_is_cleared_when_a_call_raises(self):
        state = {"broken": False}

        @distributional_test(reference=stats.norm(0, 1), n_samples=200, seed=1)
        def test_fn(rng):
            if state["broken"]:
                raise ValueError("boom")
            return rng.normal()

        test_fn()
        assert test_fn._distributional_result["passed"]
        state["broken"] = True
        with pytest.raises(RuntimeError, match="boom"):
            test_fn()
        assert test_fn._distributional_result is None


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
