"""Parameter validation and tolerance computation for stochastic tests."""

from __future__ import annotations

import math

from .types import (
    InvalidPropertyError,
    InvalidToleranceError,
    TestConfig,
)

#: Default cap on the false-pass probability: unless told otherwise, a test
#: uses ``miss_prob = max(failure_prob, DEFAULT_MISS_PROB)``.
DEFAULT_MISS_PROB = 1e-3


def resolve_miss_prob(failure_prob: float, miss_prob: float | None) -> float:
    """Return the effective false-pass budget.

    A false failure costs developer time on *every* run of a healthy test
    suite, so its budget (``failure_prob``) is typically tiny.  A false pass
    only matters when the code is actually broken, and a broken build gets
    another chance to be caught on each subsequent run -- demanding the same
    1e-8 for it would multiply the cost of every passing test for no
    practical benefit.  The default therefore floors the false-pass budget
    at ``DEFAULT_MISS_PROB`` while never making it stricter than the
    false-failure budget the user asked for.
    """
    if miss_prob is None:
        return max(failure_prob, DEFAULT_MISS_PROB)
    return miss_prob


def compute_tolerance(
    expected: float,
    atol: float,
    rtol: float,
) -> float:
    """Compute effective tolerance: tol = atol + rtol * |expected|.

    Raises :class:`InvalidToleranceError` when the inputs are invalid.
    """
    if not math.isfinite(expected):
        raise InvalidToleranceError(f"expected must be finite, got {expected}")
    if not (math.isfinite(atol) and math.isfinite(rtol)):
        raise InvalidToleranceError(f"atol and rtol must be finite, got atol={atol}, rtol={rtol}")
    if atol < 0:
        raise InvalidToleranceError(f"atol must be non-negative, got {atol}")
    if rtol < 0:
        raise InvalidToleranceError(f"rtol must be non-negative, got {rtol}")
    if atol == 0 and rtol == 0:
        raise InvalidToleranceError("At least one of atol or rtol must be positive")
    if expected == 0 and rtol > 0 and atol == 0:
        raise InvalidToleranceError(
            "Relative tolerance alone is meaningless when expected=0; set atol > 0"
        )
    return atol + rtol * abs(expected)


def validate_and_build_config(
    *,
    expected: float,
    atol: float = 0.0,
    rtol: float = 0.0,
    failure_prob: float = 1e-8,
    bounds: tuple[float, float] | None = None,
    variance: float | None = None,
    sub_gaussian_param: float | None = None,
    symmetric: bool = False,
    moment_bound: tuple[float, float] | None = None,
    side: str = "two-sided",
    miss_prob: float | None = None,
) -> TestConfig:
    """Validate all decorator parameters and return a :class:`TestConfig`."""

    # --- tolerance ---
    tol = compute_tolerance(expected, atol, rtol)

    # --- failure_prob / miss_prob ---
    if not (0 < failure_prob < 1):
        raise InvalidPropertyError(f"failure_prob must be in (0, 1), got {failure_prob}")
    if miss_prob is not None and not (0 < miss_prob < 1):
        raise InvalidPropertyError(f"miss_prob must be in (0, 1), got {miss_prob}")
    miss_prob = resolve_miss_prob(failure_prob, miss_prob)

    # --- side ---
    valid_sides = {"two-sided", "greater", "less"}
    if side not in valid_sides:
        raise InvalidPropertyError(f"side must be one of {valid_sides}, got {side!r}")

    # --- bounds ---
    if bounds is not None:
        if len(bounds) != 2:
            raise InvalidPropertyError("bounds must be a 2-tuple (a, b)")
        a, b = bounds
        if not (math.isfinite(a) and math.isfinite(b)):
            raise InvalidPropertyError(f"bounds must be finite, got ({a}, {b})")
        if a >= b:
            raise InvalidPropertyError(f"bounds must satisfy a < b, got ({a}, {b})")
        # An expected value outside the bounds by rounding noise only (e.g.
        # ``0.1 + 0.2`` against an upper bound of ``0.3``) means the bound.
        noise = 8.0 * math.ulp(max(abs(a), abs(b)))
        if not a - noise <= expected <= b + noise:
            raise InvalidPropertyError(
                f"expected={expected} lies outside the declared bounds=({a}, {b}): "
                "no distribution on that range has this mean, so the declarations "
                "contradict each other"
            )
        expected = min(max(expected, a), b)

    # --- variance ---
    if variance is not None and not (0 < variance < math.inf):
        raise InvalidPropertyError(f"variance must be positive and finite, got {variance}")

    # --- sub_gaussian_param ---
    if sub_gaussian_param is not None and not (0 < sub_gaussian_param < math.inf):
        raise InvalidPropertyError(
            f"sub_gaussian_param must be positive and finite, got {sub_gaussian_param}"
        )

    # --- moment_bound ---
    if moment_bound is not None:
        if len(moment_bound) != 2:
            raise InvalidPropertyError("moment_bound must be a 2-tuple (p, M)")
        p, m = moment_bound
        if p <= 1:
            raise InvalidPropertyError(f"moment_bound p must be > 1, got {p}")
        if not (0 < m < math.inf):
            raise InvalidPropertyError(f"moment_bound M must be positive and finite, got {m}")
        if not math.isfinite(p):
            raise InvalidPropertyError(f"moment_bound p must be finite, got {p}")

    # --- at least one property ---
    has_property = any(
        [
            bounds is not None,
            variance is not None,
            sub_gaussian_param is not None,
            moment_bound is not None,
        ]
    )
    if not has_property:
        raise InvalidPropertyError(
            "At least one distributional property must be declared "
            "(bounds, variance, sub_gaussian_param, or moment_bound)"
        )

    # --- symmetric requires bounds and an interior expected value ---
    if symmetric:
        if bounds is None:
            raise InvalidPropertyError("symmetric=True requires bounds=(a, b) to be declared")
        a, b = bounds
        if not a < expected < b:
            raise InvalidPropertyError(
                "symmetric=True requires a < expected < b (a distribution symmetric "
                f"about its mean cannot have its mean on the boundary), got "
                f"expected={expected} with bounds=({a}, {b})"
            )

    return TestConfig(
        expected=expected,
        tol=tol,
        failure_prob=failure_prob,
        side=side,
        bounds=bounds,
        variance=variance,
        sub_gaussian_param=sub_gaussian_param,
        symmetric=symmetric,
        moment_bound=moment_bound,
        miss_prob=miss_prob,
    )
