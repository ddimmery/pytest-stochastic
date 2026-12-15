"""Bound selection and test planning.

Given declared distributional properties, tolerance, error budgets and test
sidedness, selects the concentration bound requiring the fewest samples and
lays out how a test spends its error budgets between the sequential stage
and the fixed-sample-size fallback.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .bounds import _log_inv_delta, applicable_bounds
from .types import BoundStrategy, NoApplicableBoundError, TestConfig


def select_bound(
    declared_properties: dict[str, object],
    tolerance: float,
    failure_prob: float,
    side: str = "two-sided",
    expected: float | None = None,
    miss_prob: float | None = None,
) -> tuple[BoundStrategy, int]:
    """Select the tightest applicable bound and return it with the required *n*.

    Parameters
    ----------
    declared_properties:
        The declared distributional properties.
    tolerance:
        The effective tolerance.
    failure_prob:
        Budget for a false failure.
    side:
        ``"two-sided"``, ``"greater"`` or ``"less"``.
    expected:
        The expected value.  Bounds that exploit where the mean sits inside
        the declared range need it; without it they fall back to Hoeffding.
    miss_prob:
        Budget for a false pass (optional; see :class:`TestConfig`).

    Returns
    -------
    (bound, n)
        The :class:`BoundStrategy` requiring the fewest samples and the
        corresponding sample count.

    Raises
    ------
    NoApplicableBoundError
        If no bound in the registry is applicable with the given properties.
    """
    candidates = applicable_bounds(declared_properties, side)
    if not candidates:
        raise NoApplicableBoundError(
            "No concentration bound is applicable with the declared properties. "
            "Provide at least one of: bounds=(a, b), variance=sigma^2, "
            "moment_bound=(p, M), or sub_gaussian_param=sigma."
        )

    best_bound: BoundStrategy | None = None
    best_n = float("inf")

    for bound in candidates:
        n = bound.compute_n(
            tolerance,
            failure_prob,
            side=side,
            expected=expected,
            miss_prob=miss_prob,
            **declared_properties,
        )
        if n < best_n:
            best_n = n
            best_bound = bound

    assert best_bound is not None  # guaranteed by non-empty candidates
    return best_bound, int(best_n)


@dataclass(frozen=True)
class TestPlan:
    """How one stochastic test will be executed.

    The test draws at most ``n_max`` samples.  With ``sequential=True`` it
    monitors anytime-valid evidence after every sample and stops as soon as
    a verdict is certified; if it reaches ``n_max`` undecided, the classical
    fixed-sample-size rule of ``bound`` decides.  The two stages share the
    error budgets by a union bound:

    * false failure: ``alpha_seq + fixed_config.failure_prob <= failure_prob``
    * false pass:    ``beta_seq + (fixed stage false-pass) <= miss_prob``

    Attributes
    ----------
    config:
        The user-facing configuration.
    properties:
        Declared properties plus any tuned variance.
    bound:
        The fixed-sample-size bound behind ``n_max``.
    n_max:
        Worst-case number of samples.
    sequential:
        Whether early stopping is enabled.
    fixed_config:
        ``config`` with the budgets the fixed-sample-size stage is sized for.
    alpha_seq, beta_seq:
        False-failure / false-pass budgets of the sequential stage (zero
        when ``sequential`` is off).
    """

    __test__ = False  # not a pytest test class

    config: TestConfig
    properties: dict[str, object]
    bound: BoundStrategy
    n_max: int
    sequential: bool
    fixed_config: TestConfig
    alpha_seq: float
    beta_seq: float

    @property
    def log_term(self) -> float:
        """``ln(1 / tail)`` for the per-tail budget of the fixed stage."""
        fixed = self.fixed_config
        return _log_inv_delta(fixed.failure_prob, fixed.side, fixed.miss_prob)


def build_plan(
    config: TestConfig,
    properties: dict[str, object] | None = None,
    sequential: bool = True,
) -> TestPlan:
    """Split the error budgets and size the test.

    Without early stopping the whole false-failure budget goes to the
    fixed-sample-size rule, which is additionally sized so that a false pass
    has probability at most ``miss_prob``.

    With early stopping each budget is shared between the two stages.  Half
    of ``failure_prob`` goes to each.  A fixed-*n* rule sized for a per-tail
    budget ``tail`` passes falsely with probability at most ``tail``, so the
    fixed stage is given ``tail = min(failure_prob / (2 k), miss_prob / 2)``
    (``k`` = number of tails) and the sequential stage receives the rest of
    ``miss_prob``.  The price of the split is a worst-case sample count a few
    percent above the non-sequential one.
    """
    if properties is None:
        properties = dict(config.declared_properties)
    alpha = config.failure_prob
    beta = config.miss_prob if config.miss_prob is not None else alpha
    k_side = 2 if config.side == "two-sided" else 1

    if sequential:
        alpha_fixed = alpha / 2
        beta_fixed = min(beta / 2, alpha_fixed / k_side)
        alpha_seq = alpha - alpha_fixed
        beta_seq = beta - beta_fixed
    else:
        alpha_fixed = alpha
        beta_fixed = min(beta, alpha / k_side)
        alpha_seq = beta_seq = 0.0

    fixed_config = dataclasses.replace(config, failure_prob=alpha_fixed, miss_prob=beta_fixed)
    bound, n_max = select_bound(
        properties,
        config.tol,
        alpha_fixed,
        config.side,
        expected=config.expected,
        miss_prob=beta_fixed,
    )
    return TestPlan(
        config=config,
        properties=properties,
        bound=bound,
        n_max=n_max,
        sequential=sequential,
        fixed_config=fixed_config,
        alpha_seq=alpha_seq,
        beta_seq=beta_seq,
    )
