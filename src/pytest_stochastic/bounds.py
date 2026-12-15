"""Concentration inequality registry.

Each bound computes the number of samples *n* at which the fixed-sample-size
rule "pass iff the estimate is within *tol* of *expected*" honours both
error guarantees:

* a **false failure** (the mean satisfies the claim, yet the test fails) has
  probability at most ``failure_prob``, and
* a **false pass** (the mean is off by at least ``2 tol``, yet the test
  passes) has probability at most ``miss_prob``.

Both reduce to tail events of the estimator.  For translation-invariant
bounds (Hoeffding, Bernstein, sub-Gaussian, median-of-means, Catoni) every
such event is "the estimator deviates from the true mean by ``tol`` in one
direction", so a single per-tail budget settles *n*.  Bounds that exploit
where the mean sits inside the declared range (Chernoff-KL, Bentkus, the
symmetric bound) evaluate each event at its own mean.
"""

from __future__ import annotations

import math

from scipy import special as sp_special

from .types import BoundStrategy, EstimatorType, InvalidPropertyError

# ---------------------------------------------------------------------------
# Helper: side support predicates
# ---------------------------------------------------------------------------


def _supports_any_side(side: str) -> bool:
    return side in {"two-sided", "greater", "less"}


def _supports_two_sided_only(side: str) -> bool:
    return side == "two-sided"


def _log_inv_delta(failure_prob: float, side: str, miss_prob: float | None = None) -> float:
    """Return ``ln(1 / tail)`` for the per-tail error budget.

    A two-sided test can fail falsely through either tail, so the
    false-failure budget is split in two (``ln(2 / δ)``); a one-sided test
    spends it on a single tail (``ln(1 / δ)``).  A false pass always goes
    through one tail, so *miss_prob* (when given) applies undivided, and the
    binding budget is the smaller of the two.
    """
    k = 2 if side == "two-sided" else 1
    tail = failure_prob / k
    if miss_prob is not None:
        tail = min(tail, miss_prob)
    return math.log(1.0 / tail)


def _log_term(failure_prob: float, props: dict[str, object]) -> float:
    side = str(props.get("side", "two-sided"))
    miss = props.get("miss_prob")
    return _log_inv_delta(failure_prob, side, None if miss is None else float(miss))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Moment helpers shared with the runtime estimators and e-processes
# ---------------------------------------------------------------------------


def second_moment_bound(props: dict[str, object]) -> float | None:
    """Smallest bound on ``E|X - mu|^2`` implied by the declared properties.

    Sources: ``variance``, ``variance_tuned``, and ``moment_bound=(p, M)``
    with ``p >= 2`` (by Lyapunov's inequality ``E|X - mu|^2 <= M^(2/p)``).
    """
    candidates: list[float] = []
    for key in ("variance", "variance_tuned"):
        value = props.get(key)
        if value is not None:
            candidates.append(float(value))  # type: ignore[arg-type]
    moment = props.get("moment_bound")
    if moment is not None:
        p, m = (float(v) for v in moment)  # type: ignore[union-attr]
        if p >= 2.0:
            candidates.append(m ** (2.0 / p))
    return min(candidates) if candidates else None


def low_moment_bound(props: dict[str, object]) -> tuple[float, float] | None:
    """Return ``(p, M)`` when a moment bound with ``1 < p < 2`` is declared."""
    moment = props.get("moment_bound")
    if moment is None:
        return None
    p, m = (float(v) for v in moment)  # type: ignore[union-attr]
    return (p, m) if p < 2.0 else None


# ---------------------------------------------------------------------------
# Individual bound implementations
# ---------------------------------------------------------------------------


def _mom_num_blocks(failure_prob: float, side: str, miss_prob: float | None = None) -> int:
    """Number of median-of-means blocks: k = ceil(8 ln(1/tail)).

    Each block fails (deviates by more than epsilon) with probability at most
    1/4 by Chebyshev, so the median fails only if at least k/2 blocks fail;
    by Hoeffding on the Bernoulli(1/4) failure indicators,
    P(Bin(k, 1/4) >= k/2) <= exp(-2 k (1/4)^2) = exp(-k/8) <= tail.
    """
    return math.ceil(8 * _log_inv_delta(failure_prob, side, miss_prob))


def _mom_blocks_from_log(log_term: float) -> int:
    return math.ceil(8 * log_term)


def _median_of_means_n(tol: float, failure_prob: float, **props: object) -> int:
    """k = ceil(8 ln(1/tail)) blocks of size ceil(4 sigma^2 / epsilon^2).

    Block size 4 sigma^2 / eps^2 makes the per-block Chebyshev failure
    probability at most 1/4, which the median argument requires (block size
    2 sigma^2 / eps^2 would give 1/2 and yield no guarantee at all).
    """
    variance = float(props["variance"])  # type: ignore[arg-type]
    k = _mom_blocks_from_log(_log_term(failure_prob, props))
    block_size = math.ceil(4 * variance / tol**2)
    return k * block_size


def catoni_design(
    tol: float, log_term: float, props: dict[str, object]
) -> tuple[int, float, float]:
    """Choose the heavy-tail design: returns ``(n, p, M)``.

    Two constructions are available and the cheaper applicable one wins:

    p = 2 (finite variance, ``M >= sigma^2``): Catoni's M-estimator (Catoni
    2012, Ann. IHP 48(4)) achieves ``|mu_hat - mu| < eps`` with probability
    ``>= 1 - tail`` per side once

        n = ceil(2 ln(1/tail) (M / eps^2 + 1)).

    The "+1" is the finite-n correction: the Chernoff argument evaluates
    E(X - m)^2 = sigma^2 + eps^2 at the test points m = mu +/- eps.

    1 < p < 2 (possibly infinite variance): median-of-means on blocks sized
    via the von Bahr-Esseen inequality (1965), E|sum (X_i - mu)|^p <= 2 n M,
    so a block of size B satisfies P(|block mean - mu| >= eps)
    <= 2 M / (B^(p-1) eps^p) <= 1/4 once B = ceil((8 M / eps^p)^(1/(p-1)));
    k = ceil(8 ln(1/tail)) blocks then give failure <= tail (cf. Bubeck,
    Cesa-Bianchi & Lugosi 2013, "Bandits with heavy tail").

    The runtime estimator calls this same function, so the estimator always
    matches the construction the sample size was computed for.
    """
    candidates: list[tuple[int, float, float]] = []
    variance = second_moment_bound(props)
    if variance is not None:
        candidates.append((math.ceil(2 * log_term * (variance / tol**2 + 1)), 2.0, variance))
    low = low_moment_bound(props)
    if low is not None:
        p, m = low
        block_size = math.ceil((8 * m / tol**p) ** (1 / (p - 1)))
        candidates.append((_mom_blocks_from_log(log_term) * block_size, p, m))
    if not candidates:  # pragma: no cover - guarded by the registry
        raise InvalidPropertyError("The catoni bound requires variance or moment_bound")
    # Smallest n first; on ties prefer the M-estimator (p = 2).
    return min(candidates, key=lambda c: (c[0], -c[1]))


def _catoni_n(tol: float, failure_prob: float, **props: object) -> int:
    """Sample size under a central-moment bound; see :func:`catoni_design`."""
    return catoni_design(tol, _log_term(failure_prob, props), props)[0]


def _hoeffding_n(tol: float, failure_prob: float, **props: object) -> int:
    """n = ceil((b - a)^2 * ln(1/tail) / (2 * epsilon^2))."""
    a, b = props["bounds"]  # type: ignore[index]
    a, b = float(a), float(b)
    return math.ceil((b - a) ** 2 * _log_term(failure_prob, props) / (2 * tol**2))


def _symmetric_half_width(mean: float, a: float, b: float) -> float:
    """ess sup |X - mean| for a distribution on [a, b] symmetric about *mean*."""
    return min(b - mean, mean - a)


def _anderson_n(tol: float, failure_prob: float, **props: object) -> int:
    """Hoeffding on the reduced support of a symmetric distribution.

    A distribution symmetric about its mean mu with support in [a, b]
    actually has ess sup |X - mu| <= w(mu) := min(b - mu, mu - a): any mass
    at mu + d with d > w(mu) would require matching mass at mu - d outside
    [a, b].  Hoeffding therefore applies with range 2 w(mu):

        n >= 2 w(mu)^2 ln(1/tail) / eps^2.

    Under the claim (mu = expected) the relevant width is w(expected).  For
    the false-pass guarantee the mean sits at ``expected +/- 2 tol`` or
    beyond, where the reduced support can be *wider*; the worst case is at
    the boundary itself (w(mu) / (|mu - expected| - tol) decreases as mu
    moves further out), so n is taken as the maximum over the claim and
    every feasible boundary.

    Strictly better than Hoeffding when *expected* is off-center in [a, b];
    identical when centered.
    """
    a, b = props["bounds"]  # type: ignore[index]
    a, b = float(a), float(b)
    if props.get("expected") is None:
        return _hoeffding_n(tol, failure_prob, **props)
    expected = float(props["expected"])  # type: ignore[arg-type]
    w = _symmetric_half_width(expected, a, b)
    if w <= 0:
        raise InvalidPropertyError(
            "The symmetric (anderson) bound requires a < expected < b, got "
            f"expected={expected} with bounds=({a}, {b})"
        )
    for boundary in (expected - 2 * tol, expected + 2 * tol):
        if a < boundary < b:
            w = max(w, _symmetric_half_width(boundary, a, b))
    return math.ceil(2 * w**2 * _log_term(failure_prob, props) / tol**2)


# -- Bounds that use where the mean sits inside [a, b] ----------------------


def _unit_tail_events(tol: float, props: dict[str, object]) -> list[tuple[float, float]]:
    """Tail events the fixed-n rule must control, on the unit interval.

    Samples are rescaled to [0, 1].  Each returned ``(p, t)`` stands for the
    upper-tail event ``sample mean >= p + t`` for a distribution with mean
    ``p`` (lower-tail events are mirrored through ``x -> 1 - x``); the rule
    is sound once every event has probability at most the per-tail budget.

    With mu0 the expected value and eps the tolerance:

    * claim true, two-sided / less: mean mu0, estimate >= mu0 + eps;
    * claim true, two-sided / greater: mean mu0, estimate <= mu0 - eps;
    * mean >= mu0 + 2 eps (two-sided / less): estimate <= mu0 + eps;
    * mean <= mu0 - 2 eps (two-sided / greater): estimate >= mu0 - eps.

    For composite hypotheses the boundary mean is the worst case, because
    both the KL exponent and the binomial tail are monotone in the mean.
    Events that cannot occur on [0, 1] are dropped.
    """
    a, b = props["bounds"]  # type: ignore[index]
    a, b = float(a), float(b)
    side = str(props.get("side", "two-sided"))
    t = tol / (b - a)
    expected = props["expected"]
    p0 = (float(expected) - a) / (b - a)  # type: ignore[arg-type]

    # Rounding noise of a rescaled mean: a few units in the last place of the
    # declared bounds.  Anything further from 0 or 1 is a genuine hypothesis
    # and must not be moved onto the edge (where it would become vacuous).
    noise = 8.0 * math.ulp(max(abs(a), abs(b))) / (b - a)

    def snap(p: float) -> float:
        if abs(p) <= noise:
            return 0.0
        if abs(p - 1.0) <= noise:
            return 1.0
        return p

    p0 = snap(p0)
    if not 0.0 <= p0 <= 1.0:
        raise InvalidPropertyError(
            f"expected={expected} lies outside the declared bounds=({a}, {b})"
        )

    upper_means: list[float] = []  # means whose upper tail matters
    lower_means: list[float] = []  # means whose lower tail matters
    if side in ("two-sided", "less"):
        upper_means.append(p0)
        hi = snap(p0 + 2 * t)
        if hi <= 1.0:
            lower_means.append(hi)
    if side in ("two-sided", "greater"):
        lower_means.append(p0)
        lo = snap(p0 - 2 * t)
        if lo >= 0.0:
            upper_means.append(lo)

    events = [(p, t) for p in upper_means] + [(1.0 - p, t) for p in lower_means]
    # p == 0 means the samples are constant (no deviation possible), and
    # p + t > 1 asks for a sample mean beyond the support.
    return [(p, t) for p, t in events if p > 0.0 and p + t <= 1.0 + noise]


def _entropy_kernel(x: float) -> float:
    """``h(x) = (1 + x) log(1 + x) - x`` for ``x >= -1``, accurately.

    ``h`` is about ``x^2 / 2`` near zero, where the textbook expression
    cancels catastrophically; there the Taylor series is summed instead.
    """
    if x <= -1.0:
        return 1.0
    if abs(x) < 1e-2:
        # h(x) = sum_{k >= 2} (-x)^k / (k (k - 1))
        total, power = 0.0, 1.0
        for k in range(2, 12):
            power *= -x
            total += power * -x / (k * (k - 1))
        return total
    return (1.0 + x) * math.log1p(x) - x


def _bernoulli_kl(p: float, t: float) -> float:
    """KL(Bernoulli(p + t) || Bernoulli(p)) for 0 < p < p + t <= 1.

    Evaluated as ``p h(t / p) + (1 - p) h(-t / (1 - p))`` with
    ``h(x) = (1 + x) log(1 + x) - x``: both terms are non-negative, so the
    result keeps its accuracy however small the gap ``t`` is (the plain
    logarithms cancel to about ``t^2`` and lose every digit once ``t`` is
    below about 1e-8).  Pinsker's inequality ``KL >= 2 t^2`` is applied as a
    floor, so rounding can never make the exponent worse than Hoeffding's.
    """
    if p + t >= 1.0:
        return max(-math.log(p), 2.0 * t * t)
    kl = p * _entropy_kernel(t / p) + (1.0 - p) * _entropy_kernel(-t / (1.0 - p))
    return max(kl, 2.0 * t * t)


def _chernoff_kl_n(tol: float, failure_prob: float, **props: object) -> int:
    """Chernoff-Hoeffding bound in its tight relative-entropy form.

    Hoeffding (1963, Thm 1): for independent samples in [0, 1] with mean p,

        P(sample mean >= p + t) <= exp(-n KL(p + t || p)),

    where KL is the Bernoulli relative entropy.  Since KL(p + t || p) >= 2 t^2
    this never needs more samples than the familiar Hoeffding bound, and it
    needs far fewer when the mean is close to the edge of the range (e.g. an
    accuracy near 1 or an error rate near 0).

    The exponent depends on the mean, so the bound needs the ``expected``
    value; without one it reduces to plain Hoeffding.
    """
    if props.get("expected") is None:
        return _hoeffding_n(tol, failure_prob, **props)
    log_term = _log_term(failure_prob, props)
    n = 1
    for p, t in _unit_tail_events(tol, props):
        n = max(n, math.ceil(log_term / _bernoulli_kl(p, t)))
    return n


#: Bentkus (2004) constant.  Theorem 1.1 holds with e^2/2 under a variance
#: condition; for [0, 1]-valued summands the sharper constant e is commonly
#: quoted.  The larger value is used so that either statement suffices.
_BENTKUS_C = math.e**2 / 2


#: Largest *n* at which the binomial tail can be evaluated (SciPy's
#: ``bdtrc`` returns NaN from n = 2^31).
_BENTKUS_MAX_N = 2**31 - 1


def _binomial_upper_tail(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sp_special.bdtrc(k - 1, n, p))


def _bentkus_n(tol: float, failure_prob: float, **props: object) -> int:
    """Numerically invert the Bentkus binomial tail bound.

    Bentkus (2004, Ann. Probab. 32(2)): for independent summands in [0, 1]
    with mean p, P(S_n >= x) <= c P°(Bin(n, p) >= x), where P° is the
    log-concave interpolation of the binomial survival function.  Since P°
    is non-increasing, P°(x) <= P(Bin >= floor(x)); the tail is therefore
    evaluated at floor(n (p + t)) to stay on the conservative side.

    The binomial comparison is made at the mean each tail event actually has
    (see :func:`_unit_tail_events`), which is what makes the bound sharp for
    means near the edge of the range.  It therefore needs the ``expected``
    value; without one it reduces to plain Hoeffding.

    The binomial tail cannot be evaluated for astronomically large *n*.
    There the sample size of the relative-entropy Chernoff bound, which
    controls the same tail events, is returned instead: always a valid
    answer, and the difference between the two is immaterial at that size.
    """
    if props.get("expected") is None:
        return _hoeffding_n(tol, failure_prob, **props)
    events = _unit_tail_events(tol, props)
    if not events:
        return 1
    n_chernoff = _chernoff_kl_n(tol, failure_prob, **props)
    if n_chernoff > _BENTKUS_MAX_N // 2:
        return n_chernoff
    budget = math.exp(-_log_term(failure_prob, props))

    def holds(n: int) -> bool:
        return all(
            _BENTKUS_C * _binomial_upper_tail(math.floor(n * (p + t) - 1e-9), n, p) <= budget
            for p, t in events
        )

    # Establish a verified upper bracket by doubling ...
    lo, hi = 1, 1
    while not holds(hi):
        if hi >= _BENTKUS_MAX_N:  # pragma: no cover - Bentkus needs barely more than Chernoff
            return n_chernoff
        lo = hi + 1
        hi = min(2 * hi, _BENTKUS_MAX_N)

    # ... bisect for the smallest n where the bound holds ...
    while lo < hi:
        mid = (lo + hi) // 2
        if holds(mid):
            hi = mid
        else:
            lo = mid + 1

    # ... and guard against non-monotonicity of the discrete tail (parity
    # effects of the floor): soundness only requires the bound to hold at
    # the n actually used.
    while not holds(lo):  # pragma: no cover - the bracket's upper end holds
        lo += 1
    return lo


def _bernstein_n(tol: float, failure_prob: float, **props: object) -> int:
    """n = ceil(2 sigma^2 ln(1/tail) / eps^2 + 2(b-a) ln(1/tail) / (3 eps))."""
    a, b = props["bounds"]  # type: ignore[index]
    a, b = float(a), float(b)
    variance = float(props["variance"])  # type: ignore[arg-type]
    log_term = _log_term(failure_prob, props)
    return math.ceil(2 * variance * log_term / tol**2 + 2 * (b - a) * log_term / (3 * tol))


def _bernstein_tuned_n(tol: float, failure_prob: float, **props: object) -> int:
    """Bernstein with machine-discovered variance from --stochastic-tune.

    Same formula as Bernstein, but uses variance_tuned (the UCB from tuning)
    instead of a user-declared variance.
    """
    a, b = props["bounds"]  # type: ignore[index]
    a, b = float(a), float(b)
    variance = float(props["variance_tuned"])  # type: ignore[arg-type]
    log_term = _log_term(failure_prob, props)
    return math.ceil(2 * variance * log_term / tol**2 + 2 * (b - a) * log_term / (3 * tol))


def _sub_gaussian_n(tol: float, failure_prob: float, **props: object) -> int:
    """n = ceil(2 sigma^2 ln(1/tail) / epsilon^2)."""
    sigma = float(props["sub_gaussian_param"])  # type: ignore[arg-type]
    return math.ceil(2 * sigma**2 * _log_term(failure_prob, props) / tol**2)


# ---------------------------------------------------------------------------
# Bound registry
# ---------------------------------------------------------------------------

BOUND_REGISTRY: list[BoundStrategy] = [
    BoundStrategy(
        name="median_of_means",
        required_properties=frozenset({"variance"}),
        optional_properties=frozenset(),
        compute_n=_median_of_means_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.MEDIAN_OF_MEANS,
        description="Median-of-means; sub-Gaussian rate with only finite variance",
    ),
    BoundStrategy(
        name="catoni",
        required_properties=frozenset(),
        optional_properties=frozenset(),
        any_of=frozenset({"variance", "variance_tuned", "moment_bound"}),
        compute_n=_catoni_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.CATONI_M_ESTIMATOR,
        description="Catoni M-estimator (finite variance) / median-of-means (p < 2) "
        "for heavy tails",
    ),
    BoundStrategy(
        name="hoeffding",
        required_properties=frozenset({"bounds"}),
        optional_properties=frozenset(),
        compute_n=_hoeffding_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Hoeffding's inequality for bounded random variables",
    ),
    BoundStrategy(
        name="anderson",
        required_properties=frozenset({"bounds", "symmetric"}),
        optional_properties=frozenset(),
        compute_n=_anderson_n,
        supports_side=_supports_two_sided_only,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Hoeffding on the reduced support of a symmetric distribution; "
        "improves on Hoeffding when expected is off-center in [a, b]",
    ),
    BoundStrategy(
        name="chernoff_kl",
        required_properties=frozenset({"bounds"}),
        optional_properties=frozenset(),
        compute_n=_chernoff_kl_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Chernoff-Hoeffding relative-entropy bound; sharp when the mean "
        "is near the edge of the range",
    ),
    BoundStrategy(
        name="bentkus",
        required_properties=frozenset({"bounds"}),
        optional_properties=frozenset(),
        compute_n=_bentkus_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Bentkus binomial-tail inequality at the tested mean",
    ),
    BoundStrategy(
        name="bernstein",
        required_properties=frozenset({"bounds", "variance"}),
        optional_properties=frozenset(),
        compute_n=_bernstein_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Bernstein's inequality; tight when variance << range^2",
    ),
    BoundStrategy(
        name="bernstein_tuned",
        required_properties=frozenset({"bounds", "variance_tuned"}),
        optional_properties=frozenset(),
        compute_n=_bernstein_tuned_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Bernstein with machine-discovered variance from --stochastic-tune",
    ),
    BoundStrategy(
        name="sub_gaussian",
        required_properties=frozenset({"sub_gaussian_param"}),
        optional_properties=frozenset(),
        compute_n=_sub_gaussian_n,
        supports_side=_supports_any_side,
        estimator_type=EstimatorType.SAMPLE_MEAN,
        description="Sub-Gaussian tail bound",
    ),
]


def applicable_bounds(
    declared_properties: dict[str, object],
    side: str,
) -> list[BoundStrategy]:
    """Return all bounds whose requirements are met by *declared_properties*."""
    declared_keys = set(declared_properties.keys())
    return [b for b in BOUND_REGISTRY if b.is_applicable(declared_keys, side)]
