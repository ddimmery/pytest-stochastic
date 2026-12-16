"""Test execution runtime.

Handles RNG injection, sample collection and validation, the sequential
sampling loop, estimator computation, and assertion checking for stochastic
tests.
"""

from __future__ import annotations

import functools
import inspect
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from .bounds import _log_inv_delta, _mom_blocks_from_log, catoni_design
from .fingerprint import NULL_RECORDER, FingerprintRecorder
from .sequential import SequentialTest, bad_regions, passes_tolerance_rule
from .types import BoundStrategy, EstimatorType, PropertyViolationError, TestConfig

if TYPE_CHECKING:
    from .selection import TestPlan

# ---------------------------------------------------------------------------
# RNG injection
# ---------------------------------------------------------------------------


def _wants(func: object, name: str) -> bool:
    """Return True if *func*'s signature contains a parameter called *name*."""
    try:
        sig = inspect.signature(func)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return False
    return name in sig.parameters


def _wants_rng(func: object) -> bool:
    """Return True if *func*'s signature contains an ``rng`` parameter."""
    return _wants(func, "rng")


def make_rng(seed: int | None = None) -> tuple[np.random.Generator, int]:
    """Create a seeded :class:`numpy.random.Generator`.

    Returns ``(rng, seed)`` so the seed can be reported on failure.
    """
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)  # type: ignore[arg-type]
    rng = np.random.default_rng(seed)
    return rng, seed


def bind_sampler(
    func: object,
    rng: np.random.Generator,
    args: tuple[object, ...] = (),
    kwargs: dict[str, object] | None = None,
    recorder: FingerprintRecorder = NULL_RECORDER,
) -> Callable[[], object]:
    """Return a zero-argument callable that draws one sample from *func*.

    *args* / *kwargs* (e.g. ``self`` and pytest fixtures) are passed through
    on every call; the generator is injected when *func* has an ``rng``
    parameter, and *recorder* when it has a ``fingerprint`` parameter (by
    default a recorder that does nothing).
    """
    call_kwargs = dict(kwargs or {})
    if _wants(func, "rng"):
        call_kwargs["rng"] = rng
    if _wants(func, "fingerprint"):
        call_kwargs["fingerprint"] = recorder
    return functools.partial(func, *args, **call_kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Sample collection and validation
# ---------------------------------------------------------------------------


def to_scalar(value: object, index: int, total: int) -> float:
    """Convert one return value of a test function to a finite float.

    Accepts Python and NumPy real scalars as well as zero-dimensional
    array-likes (``np.array(0.3)``, a 0-d ``torch`` / ``jax`` tensor, ...).
    Booleans, strings, and anything with more than one element are
    rejected, as are NaN and infinite values.
    """
    scalar: float | None = None
    if isinstance(value, (bool, np.bool_, str, bytes)):
        pass
    elif isinstance(value, (int, float, np.integer, np.floating)):
        scalar = float(value)
    elif getattr(value, "ndim", None) == 0 or getattr(value, "shape", None) == ():
        try:
            scalar = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            scalar = None
    if scalar is None:
        raise TypeError(
            f"Stochastic test function must return a numeric scalar, "
            f"got {type(value).__name__} on call {index + 1}/{total}"
        )
    if not math.isfinite(scalar):
        raise ValueError(
            f"Stochastic test function returned a non-finite value ({scalar}) "
            f"on call {index + 1}/{total}"
        )
    return scalar


def _draw(call: Callable[[], object], index: int, total: int) -> float:
    try:
        value = call()
    except Exception as exc:
        raise RuntimeError(
            f"Stochastic test function raised an exception on call {index + 1}/{total}: {exc}"
        ) from exc
    return to_scalar(value, index, total)


def collect_samples(
    func: object,
    n: int,
    rng: np.random.Generator,
    args: tuple[object, ...] = (),
    kwargs: dict[str, object] | None = None,
) -> np.ndarray:
    """Call *func* n times and collect scalar return values.

    If the function signature contains an ``rng`` parameter, the generator is
    passed automatically; *args* / *kwargs* are passed through on every call.
    """
    call = bind_sampler(func, rng, args, kwargs)
    samples = np.empty(n, dtype=np.float64)
    for i in range(n):
        samples[i] = _draw(call, i, n)
    return samples


def _check_bounds(
    samples: np.ndarray,
    bounds: tuple[float, float] | None,
    offset: int = 0,
) -> tuple[int, PropertyViolationError | None]:
    """Validate *samples* against the declared *bounds*.

    Returns ``(valid, error)``: the number of leading samples inside the
    bounds and, if a sample lies outside them, the error describing the
    first violation.  Samples outside ``[a, b]`` by no more than
    floating-point noise are clipped in place rather than reported.
    """
    if bounds is None or len(samples) == 0:
        return len(samples), None
    a, b = float(bounds[0]), float(bounds[1])
    slack = 1e-12 * max(abs(a), abs(b), b - a)
    outside = (samples < a - slack) | (samples > b + slack)
    valid = len(samples)
    error = None
    if outside.any():
        valid = int(np.argmax(outside))
        error = PropertyViolationError(
            f"Sample {offset + valid + 1} = {float(samples[valid])!r} lies outside the "
            f"declared bounds=({a}, {b}). The test's guarantees assume every sample is "
            "within the declared bounds; widen the bounds or fix the code under test."
        )
    np.clip(samples[:valid], a, b, out=samples[:valid])
    return valid, error


def enforce_bounds(
    samples: np.ndarray,
    bounds: tuple[float, float] | None,
    offset: int = 0,
) -> None:
    """Check that every sample lies within the declared *bounds*.

    Values outside ``[a, b]`` by no more than floating-point noise are
    clipped; anything further out raises :class:`PropertyViolationError`,
    because every guarantee of the test is conditional on the declaration.
    """
    _, error = _check_bounds(samples, bounds, offset)
    if error is not None:
        raise error


def compute_estimate(
    samples: np.ndarray,
    estimator_type: EstimatorType,
    config: TestConfig,
    properties: dict[str, object] | None = None,
) -> float:
    """Compute the point estimate using the appropriate estimator.

    The estimators must mirror the pre-allocation formulas in
    :mod:`pytest_stochastic.bounds` exactly (same block counts, same tuning
    constants), otherwise the computed sample sizes carry no guarantee; they
    therefore derive every constant from the same helpers the bounds use.
    *properties* defaults to the properties declared on *config* and exists
    so that a tuned variance can participate.
    """
    if estimator_type == EstimatorType.SAMPLE_MEAN:
        return float(np.mean(samples))

    log_term = _log_inv_delta(config.failure_prob, config.side, config.miss_prob)

    if estimator_type == EstimatorType.MEDIAN_OF_MEANS:
        return _median_of_means(samples, _mom_blocks_from_log(log_term))

    if estimator_type == EstimatorType.CATONI_M_ESTIMATOR:
        if properties is None:
            properties = dict(config.declared_properties)
        return _catoni_estimator(samples, config.tol, log_term, properties)

    raise ValueError(f"Unknown estimator type: {estimator_type}")  # pragma: no cover


def _median_of_means(samples: np.ndarray, num_blocks: int) -> float:
    """Median-of-means estimator with the block count used for pre-allocation."""
    n = len(samples)
    k = min(num_blocks, n)  # can't have more blocks than samples
    if k == 0:
        return float("nan")
    block_size = n // k
    block_means = samples[: k * block_size].reshape(k, block_size).mean(axis=1)
    return float(np.median(block_means))


def _catoni_estimator(
    samples: np.ndarray,
    tol: float,
    log_term: float,
    properties: dict[str, object],
) -> float:
    """Estimator backing the ``catoni`` bound.

    With a second-moment bound M (p = 2) this is Catoni's M-estimator
    (Catoni 2012) with the influence function
    psi(x) = sign(x) * log(1 + |x| + x^2/2) and

        alpha = sqrt(2 ln(1/tail) / (n (M + tol^2))),

    matching the sample size computed by ``bounds.catoni_design``.  When
    that design is the median-of-means construction (1 < p < 2), the
    estimator is median-of-means with the identical block count.
    """
    n = len(samples)
    if n == 0:
        return float("nan")

    _, p, m = catoni_design(tol, log_term, properties)
    if p < 2.0:
        return _median_of_means(samples, _mom_blocks_from_log(log_term))

    alpha = math.sqrt(2 * log_term / (n * (m + tol**2)))

    def _objective(mu: float) -> float:
        x = alpha * (samples - mu)
        ax = np.abs(x)
        return float(np.sum(np.sign(x) * np.log1p(ax + ax * ax / 2)))

    # The objective is decreasing in mu with a root in [min, max]; bisect
    # down to floating-point resolution.
    lo, hi = float(np.min(samples)), float(np.max(samples))
    for _ in range(200):
        mid = (lo + hi) / 2
        if not lo < mid < hi:
            break
        if _objective(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Assertion
# ---------------------------------------------------------------------------


@dataclass
class TestResult:
    """Result of a stochastic test execution.

    Attributes
    ----------
    passed:
        The verdict.
    estimate:
        The observed estimate of the mean (the running sample mean when the
        test stopped early).
    n:
        Number of samples the verdict is based on.
    bound_name:
        The fixed-sample-size bound behind ``n_max``.
    n_max:
        Worst-case number of samples the test could have drawn.
    stopped_early:
        ``True`` when the sequential stage certified the verdict before
        ``n_max`` samples.
    fingerprint_distance:
        Set when the test passed on its fingerprint instead of running: the
        relative distance between the recomputed and the stored fingerprint.
    """

    __test__ = False  # not a pytest test class

    passed: bool
    estimate: float
    expected: float
    tol: float
    n: int
    bound_name: str
    seed: int
    message: str
    n_max: int | None = None
    stopped_early: bool = False
    fingerprint_distance: float | None = None

    @property
    def method(self) -> str:
        """Short label for what decided the test."""
        if self.fingerprint_distance is not None:
            return "fingerprint"
        return "sequential" if self.stopped_early else self.bound_name

    @property
    def detail(self) -> str:
        """Concise summary for verbose test reports."""
        if self.fingerprint_distance is not None:
            return f"[fingerprint, n={self.n}, distance={self.fingerprint_distance:.2g}]"
        n = f"{self.n}/{self.n_max}" if self.stopped_early else f"{self.n}"
        return f"[{self.method}, n={n}, observed={self.estimate:.6g}]"


def check_assertion(
    estimate: float,
    config: TestConfig,
    bound: BoundStrategy,
    n: int,
    seed: int,
) -> TestResult:
    """Check whether the estimate passes the stochastic test assertion."""
    expected = config.expected
    tol = config.tol
    side = config.side
    passed = bool(passes_tolerance_rule(estimate, config))

    if side == "two-sided":
        direction = f"|{estimate:.6g} - {expected:.6g}| = {abs(estimate - expected):.6g}"
        condition = f"< {tol:.6g}"
    elif side == "greater":
        direction = f"{estimate:.6g}"
        condition = f"> {expected - tol:.6g} (expected - tol)"
    else:  # "less"
        direction = f"{estimate:.6g}"
        condition = f"< {expected + tol:.6g} (expected + tol)"

    if passed:
        message = f"PASSED [{bound.name}, n={n}]: {direction} {condition}"
    else:
        message = (
            f"FAILED [{bound.name}, n={n}, seed={seed}]: "
            f"{direction} not {condition} "
            f"(expected={expected:.6g}, tol={tol:.6g})"
        )

    return TestResult(
        passed=passed,
        estimate=estimate,
        expected=expected,
        tol=tol,
        n=n,
        bound_name=bound.name,
        seed=seed,
        message=message,
        n_max=n,
    )


_CLAIM = {"two-sided": "==", "greater": ">=", "less": "<="}


def _sequential_result(
    passed: bool,
    mean: float,
    n: int,
    plan: TestPlan,
    seed: int,
) -> TestResult:
    """Build the result for a verdict certified by the sequential stage."""
    config = plan.config
    if passed:
        certified = " and ".join(
            f"mean {'>' if sign == 1 else '<'} {m:.6g}" for m, sign in bad_regions(config)
        )
        miss_prob = config.miss_prob if config.miss_prob is not None else config.failure_prob
        message = (
            f"PASSED [sequential, n={n}/{plan.n_max}]: observed mean {mean:.6g}; "
            f"{certified} certified at miss_prob={miss_prob:.3g}"
        )
    else:
        message = (
            f"FAILED [sequential, n={n}/{plan.n_max}, seed={seed}]: observed mean "
            f"{mean:.6g} is incompatible with mean {_CLAIM[config.side]} "
            f"{config.expected:.6g} at failure_prob={config.failure_prob:.3g} "
            f"(expected={config.expected:.6g}, tol={config.tol:.6g})"
        )
    return TestResult(
        passed=passed,
        estimate=mean,
        expected=config.expected,
        tol=config.tol,
        n=n,
        bound_name=plan.bound.name,
        seed=seed,
        message=message,
        n_max=plan.n_max,
        stopped_early=True,
    )


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

#: Initial capacity of the sample buffer when early stopping is enabled.
_INITIAL_CAPACITY = 1024

#: Clock used to pace batching (indirect so tests can substitute a fake).
_clock = time.perf_counter

#: What a call of the test function may raise that is held back until the
#: samples drawn before it have been examined: ordinary exceptions and
#: pytest's own outcomes (``pytest.fail()``, ``pytest.skip()``,
#: ``pytest.xfail()``), which derive from ``BaseException``.
_DEFERRED: tuple[type[BaseException], ...] = (
    Exception,
    pytest.fail.Exception,
    pytest.skip.Exception,
)


def _next_chunk(drawn: int, seconds_per_sample: float, seconds_per_update: float) -> int:
    """Number of samples to draw before the next evidence check.

    Evidence is evaluated at every sample, but in batches.  Stopping after
    ``n`` samples with batches of size ``c`` wastes about ``n / c``
    evaluations plus ``c / 2`` samples drawn past the stopping point; the
    batch size minimising the two together is

        c = sqrt(2 n * seconds_per_update / seconds_per_sample),

    with the number of samples drawn so far standing in for ``n``.  A test
    function much slower than an evaluation (about 0.1 ms) is therefore
    checked after every single call -- an expensive sample is never
    followed by a wasted one -- while for cheap functions the bookkeeping
    stays small next to the sampling.  A batch at most triples the number
    of samples drawn so far, so that a misleading timing of the first few
    calls cannot commit the test to a long batch.

    Batching never changes the verdict or the reported sample count: the
    stopping rule is applied to every sample inside a batch.
    """
    ratio = seconds_per_update / max(seconds_per_sample, 1e-9)
    return max(1, min(int(math.sqrt(2.0 * drawn * ratio)), 2 * drawn))


def run_test(
    func: object,
    plan: TestPlan,
    seed: int | None = None,
    args: tuple[object, ...] = (),
    kwargs: dict[str, object] | None = None,
) -> TestResult:
    """Execute one stochastic test according to *plan*."""
    rng, actual_seed = make_rng(seed)
    call = bind_sampler(func, rng, args, kwargs)
    config = plan.config
    n_max = plan.n_max

    sequential = (
        SequentialTest(config, plan.properties, plan.alpha_seq, plan.beta_seq)
        if plan.sequential
        else None
    )
    capacity = n_max if sequential is None else min(n_max, _INITIAL_CAPACITY)
    samples = np.empty(capacity, dtype=np.float64)
    drawn = 0
    chunk = n_max if sequential is None else 1
    sampling_seconds = 0.0
    update_seconds = math.inf  # fastest evaluation seen: robust to hiccups

    while drawn < n_max:
        count = min(chunk, n_max - drawn)
        if drawn + count > capacity:
            capacity = min(n_max, max(2 * capacity, drawn + count))
            grown = np.empty(capacity, dtype=np.float64)
            grown[:drawn] = samples[:drawn]
            samples = grown

        # Draw the batch.  A problem with one of its samples (an exception,
        # a pytest.fail() / pytest.skip(), a non-scalar, a value outside the
        # declared bounds) is held back until the samples before it have
        # been examined: if they already settle the test, the offending call
        # lies beyond the stopping point and would never have been made one
        # sample at a time.  This keeps the outcome independent of how the
        # stream is batched.
        error: BaseException | None = None
        got = 0
        started = _clock()
        for i in range(drawn, drawn + count):
            try:
                samples[i] = _draw(call, i, n_max)
            except _DEFERRED as exc:
                error = exc
                break
            got += 1
        sampled = _clock()

        valid, violation = _check_bounds(samples[drawn : drawn + got], config.bounds, drawn)
        if violation is not None:
            error = violation
        if sequential is not None and valid:
            decision, used = sequential.update(samples[drawn : drawn + valid])
            if decision is not None:
                return _sequential_result(
                    decision == "pass", sequential.mean, drawn + used, plan, actual_seed
                )
        if error is not None:
            raise error
        drawn += count
        if sequential is not None:
            update_seconds = min(update_seconds, _clock() - sampled)
            sampling_seconds += sampled - started
            # The slower of the latest batch and the run so far, so that
            # neither a slow start nor a slow-down is underestimated.
            per_sample = max((sampled - started) / count, sampling_seconds / drawn)
            chunk = _next_chunk(drawn, per_sample, update_seconds)

    # Undecided at the cap (or early stopping disabled): the classical
    # fixed-sample-size rule decides.
    estimate = compute_estimate(
        samples[:n_max], plan.bound.estimator_type, plan.fixed_config, plan.properties
    )
    return check_assertion(estimate, config, plan.bound, n_max, actual_seed)
