"""The ``@stochastic_test`` and ``@distributional_test`` decorators."""

from __future__ import annotations

import functools
import inspect
import math
import warnings
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from .runtime import collect_samples, make_rng, run_test
from .selection import build_plan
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


def _normalize_test_key(key: str) -> str:
    """Normalize a stored test key by dropping legacy ``.py`` path segments.

    Older versions derived keys from pytest node ids, producing e.g.
    ``tests.test_module.py.test_fn``; current keys are
    ``{module}.{qualname}``.  Stripping the ``py`` segment maps the legacy
    form onto the current one.
    """
    return ".".join(part for part in key.split(".") if part != "py")


def _tuned_entry_for(func: object) -> dict[str, object] | None:
    """Return the .stochastic.toml entry for *func*, if any.

    Matches the function's ``{module}.{qualname}`` against stored keys
    (exactly, after normalizing legacy nodeid-derived keys).  As a last
    resort, a bare function-name match is accepted only when it is unique
    across all stored keys — anything looser would risk cross-module
    collisions.
    """
    tuned = _get_tuned_params()
    if not tuned:
        return None

    module = getattr(func, "__module__", "") or ""
    qualname = getattr(func, "__qualname__", "") or ""
    func_name = getattr(func, "__name__", "") or ""
    full_key = f"{module}.{qualname}"

    for key, params in tuned.items():
        if _normalize_test_key(key) == full_key:
            return params

    # Unique bare-name fallback (e.g. keys saved from a different rootdir).
    if not func_name:
        return None
    name_matches = [
        params
        for key, params in tuned.items()
        if _normalize_test_key(key).rsplit(".", 1)[-1] == func_name
    ]
    if len(name_matches) == 1:
        return name_matches[0]
    return None


def _tuned_variance_for(func: object) -> float | None:
    """Return the tuned variance for *func* from .stochastic.toml, if any.

    Non-finite variances (e.g. ``inf`` from a degenerate tune run) are
    ignored so they cannot poison sample-size computation.
    """
    params = _tuned_entry_for(func)
    if params is None:
        return None
    variance = params.get("variance")
    if variance is None:
        return None
    value = float(variance)  # type: ignore[arg-type]
    return value if math.isfinite(value) and value > 0 else None


def _load_tuned_variance(func: object, properties: dict[str, object]) -> None:
    """If a trustworthy tuned variance is available for *func*, add it.

    A tuned variance changes the test's guarantees, so it is only used when
    it is a rigorous upper confidence bound for the test as currently
    declared:

    * the test declares ``bounds`` (the distribution-free UCB needs them),
    * the stored value was computed by that distribution-free method (the
      chi-squared fallback is exact only for Gaussian data), and
    * the bounds have not changed since tuning -- a changed range signals
      that the test itself changed and the profile is stale.
    """
    if "variance_tuned" in properties or "bounds" not in properties:
        return
    params = _tuned_entry_for(func)
    variance = _tuned_variance_for(func)
    if params is None or variance is None:
        return
    name = getattr(func, "__qualname__", repr(func))
    if params.get("method") != "maurer_pontil":
        warnings.warn(
            f"Ignoring the tuned variance for {name}: it was not computed with the "
            "distribution-free method. Re-run pytest --stochastic-tune.",
            stacklevel=4,
        )
        return
    stored_bounds = params.get("bounds")
    if stored_bounds is not None:
        declared = tuple(float(v) for v in properties["bounds"])  # type: ignore[union-attr]
        if tuple(float(v) for v in stored_bounds) != declared:  # type: ignore[union-attr]
            warnings.warn(
                f"Ignoring the tuned variance for {name}: the declared bounds changed "
                "since tuning. Re-run pytest --stochastic-tune.",
                stacklevel=4,
            )
            return
    properties["variance_tuned"] = variance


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
        # Enrich declared properties with tuned variance if available.
        properties = dict(config.declared_properties)
        _load_tuned_variance(func, properties)

        # Select the best bound, size the test, and split the error budgets.
        plan = build_plan(config, properties, sequential=sequential)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> None:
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
        wrapper._stochastic_plan = plan  # type: ignore[attr-defined]
        wrapper._stochastic_bound = plan.bound  # type: ignore[attr-defined]
        wrapper._stochastic_n = plan.n_max  # type: ignore[attr-defined]
        wrapper._stochastic_original = func  # type: ignore[attr-defined]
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
