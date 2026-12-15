"""The ``@stochastic_test`` and ``@distributional_test`` decorators."""

from __future__ import annotations

import functools
import inspect
import math
import warnings
from collections.abc import Iterable, Mapping
from typing import Any, cast

import numpy as np
from scipy import stats as scipy_stats

from .runtime import collect_samples, make_rng, run_test
from .selection import TestPlan, build_plan
from .types import ConfigurationError
from .validation import validate_and_build_config

# Marker attribute set on decorated functions so the pytest plugin can
# identify them during collection.
STOCHASTIC_TEST_MARKER = "_stochastic_test_config"

# Cache for tuned parameters (loaded once per process).
_tuned_params_cache: dict[str, dict[str, object]] | None = None


def _get_tuned_params() -> dict[str, dict[str, object]]:
    """Load and cache tuned parameters from .stochastic.toml."""
    global _tuned_params_cache
    if _tuned_params_cache is None:
        from .tune import load_tuned_params

        _tuned_params_cache = load_tuned_params()
    return _tuned_params_cache


def _reset_tuned_params_cache() -> None:
    """Invalidate the tuned-parameter cache (e.g. when the project root changes)."""
    global _tuned_params_cache
    _tuned_params_cache = None


def _tuned_entry_for(func: object) -> dict[str, object] | None:
    """Return the .stochastic.toml entry for *func*, if any.

    Entries are keyed by the function's ``{module}.{qualname}``, and only an
    exact match counts: a variance profiled for one function says nothing
    about another function that happens to share its name.
    """
    module = getattr(func, "__module__", "") or ""
    qualname = getattr(func, "__qualname__", "") or ""
    return _get_tuned_params().get(f"{module}.{qualname}")


def _tuned_variance(
    func: object,
    properties: dict[str, object],
    variants: Iterable[str],
) -> tuple[float | None, str | None]:
    """Tuned variance that applies to the collected *variants* of *func*.

    Returns ``(variance, problem)``.  A tuned variance changes the test's
    guarantees, so it is only used when it is a rigorous upper confidence
    bound for every test the function stands for, as currently declared:

    * the test declares ``bounds`` (the distribution-free UCB needs them),
    * the stored value was computed by that distribution-free method (the
      chi-squared fallback is exact only for Gaussian data),
    * the bounds have not changed since tuning -- a changed range signals
      that the test itself changed and the profile is stale, and
    * every one of *variants* (the node ids pytest collected for the
      function: one per parametrization, fixture parameter or inheriting
      class) was profiled.  Their distributions can differ arbitrarily, so
      a variant's profile vouches for that variant only.

    The variance returned is the largest over *variants*.  When there is an
    entry for the function but it cannot be used, *problem* says why.
    """
    if "bounds" not in properties:
        return None, None
    entry = _tuned_entry_for(func)
    if entry is None:
        return None, None
    if entry.get("method") != "maurer_pontil":
        return None, "it was not computed with the distribution-free method"
    declared = tuple(float(v) for v in properties["bounds"])  # type: ignore[union-attr]
    try:
        stored = tuple(float(v) for v in entry.get("bounds"))  # type: ignore[union-attr]
    except (TypeError, ValueError):
        stored = None
    if stored != declared:
        return None, "the declared bounds changed since tuning"
    stored_variants = entry.get("variants")
    if not isinstance(stored_variants, Mapping):
        return None, "it does not record which tests were profiled"
    profiled = cast("Mapping[str, Any]", stored_variants)
    values: list[float] = []
    for variant in variants:
        value = profiled.get(variant)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{variant} has not been profiled"
        if not (math.isfinite(value) and value > 0):
            return None, f"the profile of {variant} is not a usable variance"
        values.append(float(value))
    if not values:
        return None, None
    return max(values), None


def _warn_tuned_variance_ignored(func: Any, problem: str) -> None:
    """Warn, pointing at the test's definition, that its profile is unusable."""
    message = (
        f"Ignoring the tuned variance for {getattr(func, '__qualname__', func)}: {problem}. "
        "Re-run pytest --stochastic-tune."
    )
    code = getattr(func, "__code__", None)
    if code is None:
        warnings.warn(message, stacklevel=3)
    else:
        warnings.warn_explicit(
            message, UserWarning, code.co_filename, code.co_firstlineno, module=func.__module__
        )


def _set_plan(test: Any, plan: TestPlan) -> None:
    """Make *plan* the one the decorated *test* runs with."""
    test._stochastic_plan = plan
    test._stochastic_bound = plan.bound
    test._stochastic_n = plan.n_max


def apply_tuned_variance(test: Any, variants: Iterable[str]) -> None:
    """Size the decorated *test* with the tuned variance of its *variants*.

    The decorator alone cannot tell which tests a function will be collected
    as, so a freshly decorated function never uses a tuned variance.  The
    pytest plugin calls this once collection has established the node ids
    (*variants*) the function stands for; the tuned variance is then applied
    only if :func:`_tuned_variance` accepts it for all of them.  Otherwise
    the test keeps the plan built from its declarations alone and warns when
    it runs.

    Repeated calls accumulate: the plan always covers every variant seen.
    """
    seen: set[str] = test._stochastic_variants
    seen.update(variants)
    base: TestPlan = test._stochastic_base_plan
    variance, problem = _tuned_variance(test._stochastic_original, base.properties, sorted(seen))
    test._stochastic_tuned_problem = problem
    if variance is None:
        _set_plan(test, base)
        return
    properties = dict(base.properties)
    properties["variance_tuned"] = variance
    _set_plan(test, build_plan(base.config, properties, sequential=base.sequential))


def _pytest_signature(func: Any) -> inspect.Signature:
    """Signature pytest should see: the test's parameters minus ``rng``.

    Everything else (``self``, fixtures, parametrized arguments) is requested
    from pytest as usual and passed through to every call of the function.
    """
    signature = inspect.signature(func)
    parameters = [p for name, p in signature.parameters.items() if name != "rng"]
    return signature.replace(parameters=parameters, return_annotation=inspect.Signature.empty)


def stochastic_test(
    *,
    expected: float,
    atol: float = 0.0,
    rtol: float = 0.0,
    failure_prob: float = 1e-8,
    miss_prob: float | None = None,
    bounds: tuple[float, float] | None = None,
    variance: float | None = None,
    sub_gaussian_param: float | None = None,
    symmetric: bool = False,
    moment_bound: tuple[float, float] | None = None,
    side: str = "two-sided",
    seed: int | None = None,
    sequential: bool = True,
) -> Any:
    """Decorator that turns a scalar-returning function into a stochastic test.

    The decorated function is called repeatedly; each call must return one
    independent draw of the statistic whose mean is being tested.  With
    ``tol = atol + rtol * |expected|`` the test guarantees, whenever the
    declared distributional properties hold:

    * **No flakiness.**  If the mean satisfies the claim (equals *expected*;
      is at least *expected* for ``side="greater"``; at most *expected* for
      ``side="less"``), the test fails with probability at most
      *failure_prob*.
    * **Detection.**  If the mean violates the claim by ``2 * tol`` or more,
      the test passes with probability at most *miss_prob*.

    In between, the test follows the rule "pass iff the estimated mean is
    within *tol* of *expected*".

    Parameters
    ----------
    expected:
        Expected value of the test statistic.
    atol:
        Absolute tolerance.
    rtol:
        Relative tolerance (fraction of ``|expected|``).
    failure_prob:
        Bound on the probability of a false failure.
    miss_prob:
        Bound on the probability of a false pass.  Defaults to
        ``max(failure_prob, 1e-3)``: flakiness is paid for on every run and
        deserves a tiny budget, whereas a regression that slips through once
        is caught on a later run, and insisting on 1e-8 there multiplies the
        cost of every passing test.
    bounds:
        ``(a, b)`` guaranteeing each sample lies in ``[a, b]``.  Checked at
        run time: a sample outside the bounds raises
        :class:`~pytest_stochastic.PropertyViolationError`.
    variance:
        Upper bound on ``Var(X_i)``.
    sub_gaussian_param:
        Sub-Gaussian parameter sigma.
    symmetric:
        ``True`` if the distribution is symmetric about its mean.
    moment_bound:
        ``(p, M)`` such that ``E[|X - μ|^p] ≤ M`` for some ``p > 1``.
    side:
        ``"two-sided"`` (default), ``"greater"``, or ``"less"``.
    seed:
        Optional fixed RNG seed for reproducibility.
    sequential:
        If ``True`` (default) the test monitors anytime-valid evidence and
        stops as soon as its verdict is certified, typically after a small
        fraction of the worst-case sample count.  ``False`` always draws the
        full fixed sample size.
    """
    # Validate eagerly at decoration time so misconfigurations surface
    # at import, not at test execution.
    config = validate_and_build_config(
        expected=expected,
        atol=atol,
        rtol=rtol,
        failure_prob=failure_prob,
        miss_prob=miss_prob,
        bounds=bounds,
        variance=variance,
        sub_gaussian_param=sub_gaussian_param,
        symmetric=symmetric,
        moment_bound=moment_bound,
        side=side,
    )

    def decorator(func: Any) -> Any:
        # Select the best bound, size the test, and split the error budgets
        # from the declarations alone.  (A tuned variance is applied later,
        # by apply_tuned_variance, once it is known which tests the function
        # is collected as.)
        base_plan = build_plan(config, dict(config.declared_properties), sequential=sequential)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> None:
            # Never leave the result of an earlier call (e.g. of another
            # parametrization) behind if this one raises.
            wrapper._stochastic_result = None  # type: ignore[attr-defined]
            problem = wrapper._stochastic_tuned_problem  # type: ignore[attr-defined]
            if problem is not None:
                _warn_tuned_variance_ignored(func, problem)
            plan = wrapper._stochastic_plan  # type: ignore[attr-defined]
            result = run_test(func, plan, seed=seed, args=args, kwargs=kwargs)
            wrapper._stochastic_result = result  # type: ignore[attr-defined]
            if not result.passed:
                raise AssertionError(result.message)

        # pytest must see the test's own parameters minus ``rng`` (which the
        # framework injects), not the original signature.
        del wrapper.__wrapped__
        wrapper.__signature__ = _pytest_signature(func)  # type: ignore[attr-defined]

        # Attach metadata for introspection / plugin use.
        setattr(wrapper, STOCHASTIC_TEST_MARKER, config)
        wrapper._stochastic_original = func  # type: ignore[attr-defined]
        wrapper._stochastic_base_plan = base_plan  # type: ignore[attr-defined]
        wrapper._stochastic_variants = set()  # type: ignore[attr-defined]
        wrapper._stochastic_tuned_problem = None  # type: ignore[attr-defined]
        wrapper._stochastic_result = None  # type: ignore[attr-defined]
        _set_plan(wrapper, base_plan)
        return wrapper

    return decorator


# Marker attribute for distributional tests.
DISTRIBUTIONAL_TEST_MARKER = "_distributional_test_config"


def _anderson_ksamp(samples: list[np.ndarray]) -> Any:
    """k-sample Anderson-Darling test (midrank variant) on any supported SciPy.

    SciPy 1.17 introduced the ``variant`` argument and deprecated calling
    without it; earlier versions do not accept it and use the midrank
    statistic by default.
    """
    try:
        return scipy_stats.anderson_ksamp(samples, variant="midrank")
    except TypeError:
        return scipy_stats.anderson_ksamp(samples)


_VALID_DIST_TESTS = frozenset({"ks", "chi2", "anderson"})


def distributional_test(
    *,
    reference: object,
    test: str = "ks",
    significance: float = 1e-6,
    n_samples: int = 10_000,
    seed: int | None = None,
) -> Any:
    """Decorator for testing that outputs match a reference distribution.

    Parameters
    ----------
    reference:
        A scipy continuous distribution (e.g. ``scipy.stats.norm(0, 1)``).
    test:
        Statistical test to use: ``"ks"`` (Kolmogorov-Smirnov),
        ``"chi2"`` (chi-squared goodness-of-fit), or ``"anderson"``.
    significance:
        Significance level alpha. The test asserts ``p-value > significance``.
        For ``test="anderson"`` this must lie in ``[0.001, 0.25)`` because
        scipy's ``anderson_ksamp`` caps reported p-values to that range.
    n_samples:
        Number of samples to draw from the test function.
    seed:
        Optional fixed RNG seed for reproducibility.
    """
    # Validate at decoration time.
    if test not in _VALID_DIST_TESTS:
        raise ConfigurationError(
            f"Unknown distributional test {test!r}. "
            f"Choose from: {', '.join(sorted(_VALID_DIST_TESTS))}"
        )
    if not 0 < significance < 1:
        raise ConfigurationError(f"significance must be in (0, 1), got {significance}")
    if test == "anderson" and not 0.001 <= significance < 0.25:
        # scipy.stats.anderson_ksamp reports p-values only within
        # [0.001, 0.25]: below the floor the test could never fail, and at
        # or above the cap it would always fail.  (An unfloored p-value
        # would need scipy's PermutationMethod with >= 1/significance
        # resamples — impractical here; use test="ks" for exact p-values.)
        raise ConfigurationError(
            "test='anderson' requires 0.001 <= significance < 0.25 because "
            "scipy's anderson_ksamp caps p-values to that range; "
            f"got {significance}. Use test='ks' for smaller significance levels."
        )
    if n_samples < 1:
        raise ConfigurationError(f"n_samples must be positive, got {n_samples}")
    if not hasattr(reference, "cdf"):
        raise ConfigurationError("reference must be a scipy distribution with a .cdf method")

    def decorator(func: Any) -> Any:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> None:
            wrapper._distributional_result = None  # type: ignore[attr-defined]
            rng, actual_seed = make_rng(seed)
            samples = collect_samples(func, n_samples, rng, args, kwargs)

            if test == "ks":
                stat, pvalue = scipy_stats.kstest(samples, reference.cdf)
            elif test == "chi2":
                # Bin samples using quantiles of the reference distribution.
                n_bins = max(10, int(np.sqrt(n_samples)))
                edges = reference.ppf(np.linspace(0, 1, n_bins + 1))  # type: ignore[union-attr]
                observed, _ = np.histogram(samples, bins=edges)
                expected_counts = np.full(n_bins, n_samples / n_bins)
                stat, pvalue = scipy_stats.chisquare(observed, f_exp=expected_counts)
            else:  # anderson
                ref_samples = reference.rvs(size=n_samples, random_state=rng)  # type: ignore[union-attr]
                # scipy floors/caps anderson_ksamp p-values to [0.001, 0.25]
                # and warns when it does; the decoration-time significance
                # check guarantees the clamped value still compares correctly
                # against `significance`, so the warning is just noise here.
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="p-value (capped|floored)",
                        category=UserWarning,
                    )
                    result = _anderson_ksamp([samples, ref_samples])
                stat = result.statistic
                pvalue = result.pvalue

            passed = pvalue > significance

            detail = (
                f"[{test}, n={n_samples}, stat={stat:.6g}, p={pvalue:.6g}, sig={significance:.6g}]"
            )
            wrapper._distributional_result = {  # type: ignore[attr-defined]
                "passed": passed,
                "test": test,
                "n_samples": n_samples,
                "statistic": stat,
                "pvalue": pvalue,
                "significance": significance,
                "seed": actual_seed,
                "detail": detail,
            }

            if not passed:
                raise AssertionError(f"Distributional test FAILED {detail} (seed={actual_seed})")

        # pytest must see the test's own parameters minus ``rng``.
        del wrapper.__wrapped__
        wrapper.__signature__ = _pytest_signature(func)  # type: ignore[attr-defined]

        setattr(
            wrapper,
            DISTRIBUTIONAL_TEST_MARKER,
            {
                "test": test,
                "significance": significance,
                "n_samples": n_samples,
            },
        )
        return wrapper

    return decorator
