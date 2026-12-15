"""Unit tests for the test execution runtime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pytest_stochastic.runtime import (
    TestResult,
    _next_chunk,
    _wants_rng,
    bind_sampler,
    check_assertion,
    collect_samples,
    compute_estimate,
    enforce_bounds,
    make_rng,
    run_test,
    to_scalar,
)
from pytest_stochastic.selection import build_plan
from pytest_stochastic.types import (
    BoundStrategy,
    EstimatorType,
    PropertyViolationError,
    TestConfig,
)


class TestWantsRng:
    def test_with_rng_param(self):
        def f(rng):
            pass

        assert _wants_rng(f) is True

    def test_without_rng_param(self):
        def f():
            pass

        assert _wants_rng(f) is False

    def test_with_other_params(self):
        def f(x, rng, y):
            pass

        assert _wants_rng(f) is True


class TestMakeRng:
    def test_returns_generator_and_seed(self):
        rng, seed = make_rng()
        assert isinstance(rng, np.random.Generator)
        assert isinstance(seed, int)

    def test_fixed_seed_reproducible(self):
        rng1, _ = make_rng(42)
        rng2, _ = make_rng(42)
        assert rng1.random() == rng2.random()


class TestCollectSamples:
    def test_basic_collection(self):
        def f():
            return 1.0

        samples = collect_samples(f, 10, np.random.default_rng(0))
        assert len(samples) == 10
        assert all(s == 1.0 for s in samples)

    def test_with_rng(self):
        def f(rng):
            return rng.random()

        samples = collect_samples(f, 100, np.random.default_rng(0))
        assert len(samples) == 100
        assert all(0.0 <= s <= 1.0 for s in samples)

    def test_exception_handling(self):
        def f():
            raise ValueError("oops")

        with pytest.raises(RuntimeError, match="call 1/5"):
            collect_samples(f, 5, np.random.default_rng(0))

    def test_non_numeric_raises(self):
        def f():
            return "not a number"

        with pytest.raises(TypeError, match="numeric scalar"):
            collect_samples(f, 1, np.random.default_rng(0))

    def test_extra_arguments_are_passed_through(self):
        def f(scale, rng, *, shift):
            return scale * rng.random() + shift

        samples = collect_samples(f, 50, np.random.default_rng(0), (2.0,), {"shift": 10.0})
        assert all(10.0 <= s <= 12.0 for s in samples)


class TestToScalar:
    @pytest.mark.parametrize(
        "value",
        [1, 1.5, np.float32(1.5), np.int64(3), np.array(2.5), np.float64(2.5)],
    )
    def test_accepts_real_scalars_and_zero_dim_arrays(self, value):
        assert to_scalar(value, 0, 1) == float(value)

    def test_accepts_zero_dim_tensor_like(self):
        """Anything 0-d that converts with float() (torch / jax scalars)."""

        class Tensor:
            ndim = 0

            def __float__(self):
                return 0.25

        assert to_scalar(Tensor(), 0, 1) == 0.25

    @pytest.mark.parametrize(
        "value", [True, np.bool_(True), "1.0", b"1", None, [1.0], np.array([1.0]), (1.0,), 1 + 2j]
    )
    def test_rejects_non_scalars(self, value):
        with pytest.raises(TypeError, match="numeric scalar"):
            to_scalar(value, 0, 1)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), np.nan])
    def test_rejects_non_finite(self, value):
        with pytest.raises(ValueError, match=r"non-finite.*call 3/7"):
            to_scalar(value, 2, 7)


class TestEnforceBounds:
    def test_within_bounds_untouched(self):
        samples = np.array([0.0, 0.5, 1.0])
        enforce_bounds(samples, (0.0, 1.0))
        assert samples.tolist() == [0.0, 0.5, 1.0]

    def test_no_bounds_is_a_no_op(self):
        samples = np.array([-5.0, 5.0])
        enforce_bounds(samples, None)
        assert samples.tolist() == [-5.0, 5.0]

    def test_violation_raises_and_names_the_sample(self):
        samples = np.array([0.2, 0.4, 1.3, -2.0])
        with pytest.raises(
            PropertyViolationError, match=r"Sample 13 = .*1\.3.*bounds=\(0\.0, 1\.0\)"
        ):
            enforce_bounds(samples, (0.0, 1.0), offset=10)

    def test_rounding_noise_is_clipped_not_rejected(self):
        samples = np.array([1.0 + 2e-16, -1e-17])
        enforce_bounds(samples, (0.0, 1.0))
        assert samples.tolist() == [1.0, 0.0]


class TestBindSampler:
    def test_injects_rng_only_when_requested(self):
        rng = np.random.default_rng(0)
        assert bind_sampler(lambda: 3.0, rng)() == 3.0
        assert isinstance(bind_sampler(lambda rng: rng, rng)(), np.random.Generator)

    def test_binds_positional_and_keyword_arguments(self):
        rng = np.random.default_rng(0)
        call = bind_sampler(lambda a, b, rng: (a, b), rng, (1,), {"b": 2})
        assert call() == (1, 2)


def _config(
    expected: float = 0.0,
    tol: float = 0.1,
    failure_prob: float = 0.01,
    side: str = "two-sided",
    variance: float | None = 1.0,
    moment_bound: tuple[float, float] | None = None,
) -> TestConfig:
    return TestConfig(
        expected=expected,
        tol=tol,
        failure_prob=failure_prob,
        side=side,
        variance=variance,
        moment_bound=moment_bound,
    )


class TestComputeEstimate:
    def test_sample_mean(self):
        samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = compute_estimate(samples, EstimatorType.SAMPLE_MEAN, _config())
        assert result == pytest.approx(3.0)

    def test_median_of_means(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(0.0, 1.0, 10000)
        result = compute_estimate(samples, EstimatorType.MEDIAN_OF_MEANS, _config())
        assert abs(result) < 0.1  # should be near 0

    def test_catoni_estimator(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(5.0, 1.0, 1000)
        config = _config(expected=5.0, tol=0.2, moment_bound=(2.0, 1.0), variance=None)
        result = compute_estimate(samples, EstimatorType.CATONI_M_ESTIMATOR, config)
        assert abs(result - 5.0) < 0.2  # should be near 5.0

    def test_catoni_p_less_than_2_delegates_to_median_of_means(self):
        rng = np.random.default_rng(42)
        samples = rng.normal(1.0, 1.0, 5000)
        config = _config(expected=1.0, moment_bound=(1.5, 2.0), variance=None)
        catoni = compute_estimate(samples, EstimatorType.CATONI_M_ESTIMATOR, config)
        mom = compute_estimate(samples, EstimatorType.MEDIAN_OF_MEANS, config)
        assert catoni == mom

    def test_median_of_means_uses_preallocated_block_count(self):
        """The runtime estimator must use exactly the block structure the
        sample size was computed for: k blocks of n / k samples each."""
        from pytest_stochastic.bounds import _median_of_means_n, _mom_num_blocks

        rng = np.random.default_rng(3)
        for delta, side in [(0.01, "two-sided"), (1e-6, "greater")]:
            config = _config(tol=0.5, failure_prob=delta, side=side)
            n = _median_of_means_n(config.tol, delta, variance=1.0, side=side)
            k = _mom_num_blocks(delta, side)
            samples = rng.standard_t(3, n)
            expected = float(np.median(samples.reshape(k, n // k).mean(axis=1)))
            assert compute_estimate(samples, EstimatorType.MEDIAN_OF_MEANS, config) == expected

    def test_catoni_uses_declared_variance(self):
        """variance=v drives the same M-estimator as moment_bound=(2, v)."""
        rng = np.random.default_rng(5)
        samples = rng.standard_t(3, 2000)
        via_variance = compute_estimate(
            samples, EstimatorType.CATONI_M_ESTIMATOR, _config(variance=3.0)
        )
        via_moment = compute_estimate(
            samples,
            EstimatorType.CATONI_M_ESTIMATOR,
            _config(variance=None, moment_bound=(2.0, 3.0)),
        )
        assert via_variance == via_moment

    def test_catoni_solves_its_estimating_equation(self):
        import math

        from pytest_stochastic.bounds import _log_inv_delta

        rng = np.random.default_rng(11)
        samples = rng.lognormal(0.0, 1.0, 500) * 1e6  # large scale: needs relative precision
        config = _config(tol=1e5, variance=5e12)
        estimate = compute_estimate(samples, EstimatorType.CATONI_M_ESTIMATOR, config)
        log_term = _log_inv_delta(config.failure_prob, config.side)
        alpha = math.sqrt(2 * log_term / (len(samples) * (5e12 + config.tol**2)))

        def objective(mu):
            x = alpha * (samples - mu)
            return float(np.sum(np.sign(x) * np.log1p(np.abs(x) + x * x / 2)))

        step = 1e-6 * abs(estimate)
        assert objective(estimate - step) > 0 > objective(estimate + step)

    def test_catoni_respects_tuned_variance_passed_as_property(self):
        rng = np.random.default_rng(5)
        samples = rng.normal(0.0, 1.0, 500)
        config = _config(variance=None, moment_bound=None)
        with_tuned = compute_estimate(
            samples, EstimatorType.CATONI_M_ESTIMATOR, config, {"variance_tuned": 1.0}
        )
        declared = compute_estimate(
            samples, EstimatorType.CATONI_M_ESTIMATOR, _config(variance=1.0)
        )
        assert with_tuned == declared


class TestCheckAssertion:
    def _make_config(self, side="two-sided"):
        return TestConfig(expected=0.5, tol=0.05, failure_prob=1e-8, side=side, bounds=(0.0, 1.0))

    def _make_bound(self):
        return BoundStrategy(
            name="test_bound",
            required_properties=frozenset({"bounds"}),
            optional_properties=frozenset(),
            compute_n=lambda *a, **kw: 100,
            supports_side=lambda s: True,
            estimator_type=EstimatorType.SAMPLE_MEAN,
            description="test",
        )

    def test_two_sided_pass(self):
        result = check_assertion(0.52, self._make_config(), self._make_bound(), 100, 42)
        assert result.passed is True
        assert "PASSED" in result.message

    def test_two_sided_fail(self):
        result = check_assertion(0.6, self._make_config(), self._make_bound(), 100, 42)
        assert result.passed is False
        assert "FAILED" in result.message
        assert "seed=42" in result.message

    def test_greater_pass(self):
        config = self._make_config(side="greater")
        result = check_assertion(0.46, config, self._make_bound(), 100, 42)
        # 0.46 > 0.5 - 0.05 = 0.45 => pass
        assert result.passed is True

    def test_greater_fail(self):
        config = self._make_config(side="greater")
        result = check_assertion(0.44, config, self._make_bound(), 100, 42)
        # 0.44 > 0.45 => fail
        assert result.passed is False

    def test_less_pass(self):
        config = self._make_config(side="less")
        result = check_assertion(0.54, config, self._make_bound(), 100, 42)
        # 0.54 < 0.5 + 0.05 = 0.55 => pass
        assert result.passed is True

    def test_less_fail(self):
        config = self._make_config(side="less")
        result = check_assertion(0.56, config, self._make_bound(), 100, 42)
        # 0.56 < 0.55 => fail
        assert result.passed is False

    def test_result_fields(self):
        result = check_assertion(0.52, self._make_config(), self._make_bound(), 100, 42)
        assert isinstance(result, TestResult)
        assert result.estimate == 0.52
        assert result.expected == 0.5
        assert result.tol == 0.05
        assert result.n == 100
        assert result.bound_name == "test_bound"
        assert result.seed == 42
        assert result.stopped_early is False
        assert result.method == "test_bound"
        assert result.detail == "[test_bound, n=100, observed=0.52]"

    def test_boundary_estimate_fails(self):
        """The rule is strict: an estimate exactly tol away is a failure,
        matching the >= in the concentration inequalities."""
        result = check_assertion(0.625, _config(expected=0.5, tol=0.125), self._make_bound(), 9, 1)
        assert result.passed is False


def _plan(sequential=True, **overrides):
    base: dict[str, Any] = {
        "expected": 0.5,
        "tol": 0.05,
        "failure_prob": 1e-6,
        "side": "two-sided",
        "bounds": (0.0, 1.0),
        "miss_prob": 1e-3,
    }
    base.update(overrides)
    return build_plan(TestConfig(**base), sequential=sequential)


class TestRunTest:
    def test_passing_test_stops_early(self):
        plan = _plan()
        result = run_test(lambda rng: rng.random(), plan, seed=1)
        assert result.passed and result.stopped_early
        assert result.n < plan.n_max / 5
        assert result.n_max == plan.n_max
        assert result.method == "sequential"
        assert f"n={result.n}/{plan.n_max}" in result.detail
        assert result.message.startswith("PASSED [sequential")

    def test_failing_test_stops_early_and_reports_seed(self):
        plan = _plan()
        result = run_test(lambda rng: 0.8 * rng.random(), plan, seed=7)
        assert not result.passed and result.stopped_early
        assert result.n < plan.n_max / 5
        assert "FAILED [sequential" in result.message
        assert "seed=7" in result.message

    def test_cheap_function_draws_few_samples_past_the_stopping_point(self):
        calls = {"n": 0}

        def cheap(rng):
            calls["n"] += 1
            return rng.random()

        plan = _plan()
        result = run_test(cheap, plan, seed=1)
        # Batching may overshoot, but never beyond tripling the sample count.
        assert result.n <= calls["n"] <= 3 * result.n

    def test_expensive_function_is_never_called_past_the_stopping_point(self, monkeypatch):
        """The case that matters when a sample is a training run: with a
        (simulated) 30 s per call, not one call may be wasted."""
        import pytest_stochastic.runtime as runtime

        clock = {"t": 0.0}
        calls = {"n": 0}

        def fake_clock():
            clock["t"] += 5e-4  # bookkeeping far slower than it really is
            return clock["t"]

        def expensive(rng):
            calls["n"] += 1
            clock["t"] += 30.0
            return float(rng.random() < 0.5)

        monkeypatch.setattr(runtime, "_clock", fake_clock)
        result = run_test(expensive, _plan(), seed=1)
        assert result.stopped_early
        assert result.n > 100
        assert calls["n"] == result.n

    def test_batching_adapts_when_calls_slow_down(self, monkeypatch):
        """Cheap first calls must not commit the test to a long batch of
        calls that turn out to be expensive."""
        import pytest_stochastic.runtime as runtime

        clock = {"t": 0.0}
        calls = {"n": 0}

        def fake_clock():
            clock["t"] += 1e-4
            return clock["t"]

        def warming_up(rng):
            calls["n"] += 1
            clock["t"] += 1e-7 if calls["n"] <= 20 else 30.0
            return float(rng.random() < 0.5)

        monkeypatch.setattr(runtime, "_clock", fake_clock)
        result = run_test(warming_up, _plan(), seed=1)
        assert result.stopped_early
        # At most one batch (sized while calls were cheap) runs past the
        # stopping point; afterwards every call is checked individually.
        assert calls["n"] == result.n

    def test_non_sequential_draws_full_sample(self):
        calls = {"n": 0}

        def f(rng):
            calls["n"] += 1
            return rng.random()

        plan = _plan(sequential=False)
        result = run_test(f, plan, seed=1)
        assert result.passed and not result.stopped_early
        assert result.n == plan.n_max == calls["n"]
        assert result.method == plan.bound.name

    def test_undecided_at_cap_falls_back_to_fixed_rule(self):
        """A mean in the middle of the indifference zone with worst-case
        variance cannot be certified either way; the cap must decide."""
        plan = _plan(failure_prob=1e-9, miss_prob=1e-9)
        results = [
            run_test(lambda rng: float(rng.random() < 0.55), plan, seed=seed) for seed in range(8)
        ]
        at_cap = [r for r in results if not r.stopped_early]
        assert at_cap, "expected at least one run to exhaust the sample cap"
        for r in at_cap:
            assert r.n == plan.n_max
            assert r.method == plan.bound.name
            assert r.passed == (abs(r.estimate - 0.5) < 0.05)

    def test_verdict_and_sample_count_reproducible_from_seed(self):
        plan = _plan()
        first = run_test(lambda rng: rng.random(), plan, seed=99)
        second = run_test(lambda rng: rng.random(), plan, seed=99)
        assert (first.passed, first.n, first.estimate) == (
            second.passed,
            second.n,
            second.estimate,
        )

    def test_chunking_does_not_change_the_outcome(self, monkeypatch):
        """The stopping rule is evaluated at every sample, so the verdict and
        the reported n must not depend on how sampling is batched."""
        import pytest_stochastic.runtime as runtime

        plan = _plan()
        outcomes = set()
        for size in (1, 37, 10**6):
            monkeypatch.setattr(runtime, "_next_chunk", lambda *_, size=size: size)
            r = run_test(lambda rng: rng.random(), plan, seed=5)
            outcomes.add((r.passed, r.n, round(r.estimate, 12)))
        assert len(outcomes) == 1

    @pytest.mark.parametrize("size", [1, 2, 50, 10**6])
    def test_problem_beyond_the_stopping_point_is_never_seen(self, monkeypatch, size):
        """Batching draws samples past the stopping point.  An exception or
        a bounds violation among those must not surface: sampling one at a
        time, the offending call would never have been made."""
        import pytest_stochastic.runtime as runtime

        plan = _plan()
        stop = run_test(lambda rng: rng.random(), plan, seed=5).n

        def make(problem):
            calls = {"n": 0}

            def sampler(rng):
                calls["n"] += 1
                value = rng.random()
                if calls["n"] == stop + 1:
                    return problem(value)
                return value

            return sampler

        def raise_error(_):
            raise KeyError("boom")

        def pytest_fail(_):
            pytest.fail("invariant broken")

        def pytest_skip(_):
            pytest.skip("resource gone")

        monkeypatch.setattr(runtime, "_next_chunk", lambda *_: size)
        problems = (
            raise_error,
            pytest_fail,  # pytest's outcomes are BaseExceptions, not Exceptions
            pytest_skip,
            lambda v: v + 5.0,
            lambda v: float("nan"),
        )
        for problem in problems:
            result = run_test(make(problem), plan, seed=5)
            assert (result.passed, result.n) == (True, stop)

    @pytest.mark.parametrize("size", [1, 2, 50, 10**6])
    def test_problem_before_the_stopping_point_always_surfaces(self, monkeypatch, size):
        import pytest_stochastic.runtime as runtime

        plan = _plan()
        stop = run_test(lambda rng: rng.random(), plan, seed=5).n
        assert stop > 3
        calls = {"n": 0}

        def sampler(rng):
            calls["n"] += 1
            return rng.random() + (5.0 if calls["n"] == stop - 1 else 0.0)

        monkeypatch.setattr(runtime, "_next_chunk", lambda *_: size)
        with pytest.raises(PropertyViolationError, match=f"Sample {stop - 1} "):
            run_test(sampler, plan, seed=5)

    @pytest.mark.parametrize("size", [1, 2, 50, 10**6])
    @pytest.mark.parametrize(
        ("outcome", "exception"),
        [(pytest.fail, pytest.fail.Exception), (pytest.skip, pytest.skip.Exception)],
    )
    def test_pytest_outcome_before_the_stopping_point_propagates_unchanged(
        self, monkeypatch, size, outcome, exception
    ):
        """pytest.fail() / pytest.skip() inside the sampled function keep
        their meaning (they are not wrapped), whatever the batching."""
        import pytest_stochastic.runtime as runtime

        plan = _plan()
        stop = run_test(lambda rng: rng.random(), plan, seed=5).n
        calls = {"n": 0}

        def sampler(rng):
            calls["n"] += 1
            if calls["n"] == stop - 1:
                outcome("on purpose")
            return rng.random()

        monkeypatch.setattr(runtime, "_next_chunk", lambda *_: size)
        with pytest.raises(exception, match="on purpose"):
            run_test(sampler, plan, seed=5)

    def test_keyboard_interrupt_is_never_held_back(self, monkeypatch):
        import pytest_stochastic.runtime as runtime

        def sampler(rng):
            raise KeyboardInterrupt

        monkeypatch.setattr(runtime, "_next_chunk", lambda *_: 50)
        with pytest.raises(KeyboardInterrupt):
            run_test(sampler, _plan(), seed=5)

    def test_outcome_is_bit_for_bit_independent_of_batching(self, monkeypatch):
        """Decimal-valued samples with the mean on the decision threshold:
        rounding ties are common, and neither the verdict nor the reported
        estimate may depend on the (timing-driven) batch size."""
        import pytest_stochastic.runtime as runtime

        plan = _plan(tol=0.1, failure_prob=1e-3)
        for seed in range(60):
            outcomes = set()
            for size in (1, 7, 17, 10**6):
                monkeypatch.setattr(runtime, "_next_chunk", lambda *_, size=size: size)
                r = run_test(lambda rng: rng.integers(4, 9) / 10, plan, seed=seed)
                outcomes.add((r.passed, r.n, r.estimate))
            assert len(outcomes) == 1, (seed, outcomes)

    def test_out_of_bounds_sample_raises(self):
        plan = _plan()
        with pytest.raises(PropertyViolationError, match="outside the declared bounds"):
            run_test(lambda rng: 2.0 * rng.random(), plan, seed=1)

    def test_non_finite_sample_raises(self):
        plan = _plan(bounds=None, sub_gaussian_param=1.0)
        with pytest.raises(ValueError, match="non-finite"):
            run_test(lambda: float("nan"), plan, seed=1)

    def test_exception_in_function_is_wrapped_with_call_index(self):
        def boom():
            raise KeyError("missing")

        with pytest.raises(RuntimeError, match=r"call 1/\d+"):
            run_test(boom, _plan(), seed=1)

    def test_buffer_grows_beyond_initial_capacity(self):
        """A test needing more samples than the initial buffer still works."""
        plan = _plan(tol=0.004, failure_prob=1e-9, miss_prob=1e-9)
        result = run_test(lambda rng: float(rng.random() < 0.5), plan, seed=3)
        assert result.n > 1024
        assert result.passed

    def test_arguments_are_forwarded_on_every_call(self):
        plan = _plan()
        result = run_test(
            lambda scale, rng, offset: scale * rng.random() + offset,
            plan,
            seed=1,
            args=(0.5,),
            kwargs={"offset": 0.25},
        )
        assert result.passed


class TestNextChunk:
    UPDATE = 1e-4  # a typical evidence evaluation takes ~0.1 ms

    def test_expensive_samples_are_checked_one_at_a_time(self):
        """A training run per sample must never be followed by a wasted one."""
        assert _next_chunk(10_000, 30.0, self.UPDATE) == 1
        assert _next_chunk(50, 1e-2, self.UPDATE) == 1

    def test_expensive_samples_stay_single_for_any_realistic_run_length(self):
        # 10 ms per sample: a second sample per batch only after 200 samples.
        assert _next_chunk(199, 1e-2, self.UPDATE) == 1
        assert _next_chunk(10**4, 1.0, self.UPDATE) == 1

    def test_cheap_samples_are_batched(self):
        # sqrt(2 * drawn * update / sample)
        assert _next_chunk(200, 1e-6, self.UPDATE) == 200
        assert _next_chunk(5000, 1e-6, self.UPDATE) == 1000
        assert _next_chunk(200, 2e-4, self.UPDATE) == 14

    def test_batches_grow_gradually(self):
        """However cheap the first calls looked, a batch at most triples the
        number of samples drawn so far."""
        assert _next_chunk(1, 1e-9, self.UPDATE) == 2
        assert _next_chunk(3, 1e-9, self.UPDATE) == 6
        assert _next_chunk(9, 1e-9, self.UPDATE) == 18

    def test_never_zero(self):
        assert _next_chunk(0, 1e-7, self.UPDATE) == 1
        assert _next_chunk(5, 0.0, 0.0) == 1
