"""Sequential (anytime-valid) testing engine.

A fixed-sample-size test has to budget for the worst case: it draws the
full *n* demanded by its concentration inequality even when the first few
dozen samples already settle the question.  This module implements the
alternative: *test supermartingales* (e-processes) that accumulate evidence
sample by sample and let the test stop the moment a verdict is certified.

Hypotheses
----------
For a test with expected value ``mu0`` and tolerance ``tol`` the two
hypotheses are

=========== ======================= ==============================
side        OK (test should pass)   BAD (test should fail)
=========== ======================= ==============================
two-sided   ``mu == mu0``           ``|mu - mu0| >= 2 tol``
greater     ``mu >= mu0``           ``mu <= mu0 - 2 tol``
less        ``mu <= mu0``           ``mu >= mu0 + 2 tol``
=========== ======================= ==============================

These are exactly the two guarantees of the fixed-*n* rule "pass iff the
estimate is within ``tol`` of ``mu0``" once *n* makes the estimator
``tol``-accurate.  The sequential test keeps both guarantees and the same
decision rule; it merely stops as soon as the rule's current answer is
statistically certified:

* **FAIL** once an e-process for OK has exceeded ``1 / alpha`` *and* the
  running mean currently fails the tolerance rule.  By Ville's inequality
  the e-process crosses with probability at most ``alpha`` when OK holds.
* **PASS** once an e-process for every BAD region has exceeded ``1 / beta``
  *and* the running mean currently satisfies the tolerance rule.  When the
  mean really is in a BAD region, that region's e-process crosses with
  probability at most ``beta``.

Requiring agreement with the tolerance rule can only shrink the two error
events, so it costs nothing in validity; it makes the verdict inside the
indifference zone (where neither hypothesis holds) the one the fixed-*n*
rule would give.

Hypotheses next to the edge of the support
------------------------------------------
With declared ``bounds``, a hypothesis whose boundary sits on the edge of
the support is refuted by a single sample: "the mean of a ``[0, 1]``-valued
statistic is 0" is false the moment one sample is positive.  That inference
is exact, but stopping on it would decide tests in the indifference zone on
almost no evidence (an error rate of 0.2% would fail a test of "0 within
1%" as soon as an early sample happened to be an error).  The hypotheses
actually tested are therefore kept away from the edge: a boundary is never
closer to the edge of the support behind it than to the decision threshold
``expected -/+ tol`` in front of it (see :func:`bad_regions` and
:func:`ok_nulls`).  Both adjustments *enlarge* the hypothesis being
rejected, so both guarantees continue to hold -- for a slightly larger set
of distributions than promised.

Test supermartingales
---------------------
Every e-process here is a one-sided test of ``H: mean <= m`` on oriented,
centred data ``y = s (x - m)`` (``s = -1`` flips it into a test of
``mean >= m``).  It is a fixed mixture ``sum_j w_j exp(sum_i g_j(y_i))`` of
components whose per-sample factor satisfies ``E[exp(g_j(y))] <= 1`` whenever
``E[y] <= 0`` and the declared property holds:

``bounds``
    Betting / capital process, ``g = log(1 + lam y)`` with
    ``0 < lam <= 1 / |y_min|`` (Waudby-Smith & Ramdas 2024, JRSS-B).  Valid
    for any distribution on the declared range and automatically
    variance-adaptive.
``sub_gaussian_param``
    ``g = lam y - lam^2 sigma^2 / 2`` -- the defining sub-Gaussian
    moment-generating-function bound (Robbins 1970; Howard et al. 2021).
``variance`` / ``moment_bound``
    Catoni-type, ``g = phi_p(lam y) - lam^p M / p`` with the non-decreasing
    influence function ``phi_p(u) = sign(u) log(1 + |u| + |u|^p / p)``
    (Catoni 2012; Chen et al. 2021; Wang & Ramdas 2023, SPA).  Valid under
    only a ``p``-th central moment bound, ``1 < p <= 2``.

Because the mixture weights and the ``lam`` grid are fixed before any data
is seen, each mixture is a non-negative supermartingale started at 1 under
its null, with no predictability conditions to get wrong.  The grid only
affects *efficiency*: the mixture grows within ``log(1 / w_j)`` of its best
component.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bounds import low_moment_bound, second_moment_bound
from .types import TestConfig

__all__ = [
    "OneSidedEProcess",
    "SequentialTest",
    "bad_regions",
    "ok_nulls",
    "passes_tolerance_rule",
]

#: Safety margin (in nats) added to every evidence threshold so that
#: accumulated floating-point error can only make the test more conservative.
_THRESHOLD_MARGIN = 1e-9


@dataclass(frozen=True)
class _Family:
    """One family of mixture components sharing an increment formula."""

    kind: str  # "betting" | "sub_gaussian" | "catoni"
    lambdas: np.ndarray  # shape (J,)
    log_weights: np.ndarray  # shape (J,), log of within-family prior weights
    penalty: np.ndarray  # shape (J,), per-sample constant subtracted from g
    p: float = 2.0  # moment order for the Catoni family

    def increments(self, y: np.ndarray) -> np.ndarray:
        """Return ``g_j(y_i)`` as an array of shape ``(len(y), J)``."""
        u = y[:, None] * self.lambdas[None, :]
        if self.kind == "betting":
            # u >= -1 by construction (lam <= 1/|y_min|); the clip guards the
            # last ulp so log1p never sees a value below -1.  (u == -1 gives
            # -inf: that bet is bankrupt, which the mixture handles.)
            return np.log1p(np.maximum(u, -1.0))
        if self.kind == "sub_gaussian":
            return u - self.penalty[None, :]
        # Catoni-type influence function, odd and non-decreasing.
        au = np.abs(u)
        if au.max() > _CATONI_LARGE:
            log_term = _log1p_poly_large(au, self.p)
        else:
            poly = au * au / 2.0 if self.p == 2.0 else au**self.p / self.p
            log_term = np.log1p(au + poly)
        return np.sign(u) * log_term - self.penalty[None, :]


#: Beyond this ``|u|`` the Catoni influence function is evaluated in a form
#: that cannot overflow (``|u|^p`` would, from about 1e154 for p = 2).
_CATONI_LARGE = 1e100


def _log1p_poly_large(au: np.ndarray, p: float) -> np.ndarray:
    """``log(1 + au + au^p / p)`` without overflow for huge ``au``.

    For large arguments the sum is factored as
    ``(au^p / p) * (1 + p au^(1-p) + p au^-p)``.
    """
    big = au > _CATONI_LARGE
    small = np.where(big, 0.0, au)
    out = np.log1p(small + small**p / p)
    huge = au[big]
    out[big] = p * np.log(huge) - math.log(p) + np.log1p(p * huge ** (1.0 - p) + p * huge**-p)
    return out


def _geometric_weights(j: int) -> np.ndarray:
    """Log-weights proportional to 2^-i, i = 0..j-1 (most mass on the first)."""
    w = 0.5 ** np.arange(j, dtype=np.float64)
    return np.log(w / w.sum())


def _uniform_weights(j: int) -> np.ndarray:
    return np.full(j, -math.log(j))


def _betting_family(y_min: float, y_max: float, gap: float, variance: float | None) -> _Family:
    """Betting components for data in ``[y_min, y_max]`` with ``y_min < 0``.

    The Kelly-optimal bet against a mean gap ``gap`` with variance ``v`` is
    about ``gap / (v + gap^2)``, capped at ``1 / |y_min|`` (beyond which the
    capital could go negative).  The variance is unknown, so the grid spans
    from the bet for the largest variance the declarations allow up to the
    cap; the mixture then tracks whichever bet suits the data.

    Half of the prior mass sits on the cap, which is the best bet whenever
    the data vary little compared with their distance from the null -- the
    usual situation for an expensive, well-behaved test statistic, where
    every sample saved counts most.  The remaining bets share the other
    half; this costs them a few percent more samples in the high-variance
    regime, where samples are needed by the hundred anyway.
    """
    # (Any bet up to 1 / |y_min| is valid; the ceiling only keeps the grid
    # finite when the null is a denormal away from the edge of the support.)
    lam_max = min(1.0 / -y_min, 1e300)
    worst_var = (y_max - y_min) ** 2 / 4.0
    v_hi = worst_var if variance is None else min(variance, worst_var)
    lam_lo = gap / (v_hi + gap * gap)
    if lam_lo >= lam_max:
        lambdas = np.array([lam_max / 2.0, lam_max])
    else:
        j = min(12, max(2, 1 + math.ceil(math.log2(lam_max) - math.log2(lam_lo))))
        lambdas = np.geomspace(lam_lo, lam_max, j)
        lambdas[-1] = lam_max  # exact cap (geomspace may be off by an ulp)
    weights = np.full(len(lambdas), 0.5 / (len(lambdas) - 1))
    weights[-1] = 0.5
    return _Family("betting", lambdas, np.log(weights), np.zeros(len(lambdas)))


def _sub_gaussian_family(sigma: float, gap: float) -> _Family:
    """Sub-Gaussian components; ``lam = gap / sigma^2`` is the SPRT choice."""
    lambdas = (gap / sigma**2) * np.array([1.0, 2.0, 4.0])
    return _Family(
        "sub_gaussian",
        lambdas,
        _geometric_weights(len(lambdas)),
        lambdas**2 * sigma**2 / 2.0,
    )


def _catoni_family(p: float, m: float, gap: float) -> _Family:
    """Catoni-type components under ``E|X - mu|^p <= m``."""
    if p == 2.0:
        base = gap / (m + gap * gap)
        multiples = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
        log_w = _geometric_weights(len(multiples))
    else:
        # Maximise the lower bound lam*gap - lam^p * c / p on the growth rate,
        # with c >= E|y|^p + M under the design alternative.
        c = 2.0 ** (p - 1.0) * (gap**p + m) + m
        base = (gap / c) ** (1.0 / (p - 1.0))
        multiples = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
        log_w = _uniform_weights(len(multiples))
    lambdas = base * multiples
    return _Family("catoni", lambdas, log_w, lambdas**p * m / p, p=p)


class OneSidedEProcess:
    """E-process for ``H: mean <= m`` (``sign=+1``) or ``mean >= m`` (``sign=-1``).

    Parameters
    ----------
    null_mean:
        The boundary ``m`` of the null hypothesis.
    sign:
        ``+1`` tests ``mean <= m`` (large samples are evidence against it);
        ``-1`` tests ``mean >= m``.
    gap:
        The mean gap the test is designed for.  Affects only the choice of
        mixture components, never validity.
    properties:
        Declared distributional properties (``bounds``, ``variance``,
        ``variance_tuned``, ``sub_gaussian_param``, ``moment_bound``).
    """

    def __init__(
        self,
        null_mean: float,
        sign: int,
        gap: float,
        properties: dict[str, object],
    ) -> None:
        if sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        if not gap > 0:
            raise ValueError("gap must be positive")
        self.sign = sign
        #: Current log e-value (after the most recent sample).
        self.log_value = 0.0
        # Set when the null sits on (or beyond) the edge of the declared
        # support, so one sample strictly beyond it refutes the hypothesis.
        # The null is used exactly as given: moving it onto a nearby bound
        # would test a different (smaller) hypothesis.
        self._degenerate = False
        self._refuted = False

        families: list[_Family] = []
        m = float(null_mean)
        variance = second_moment_bound(properties)

        bounds = properties.get("bounds")
        if bounds is not None:
            a, b = (float(v) for v in bounds)  # type: ignore[union-attr]
            # Oriented support: y = sign * (x - m).
            y_min, y_max = (a - m, b - m) if sign == 1 else (m - b, m - a)
            if y_min >= 0.0:
                # Every admissible sample has y >= 0, so E[y] <= 0 forces
                # y == 0 almost surely: any y > 0 is conclusive.
                self._degenerate = True
            elif y_max > 0.0:
                families.append(_betting_family(y_min, y_max, gap, variance))
            # else: y_max <= 0 -- the hypothesis is implied by the bounds, so
            # the bounds alone can never refute it (no betting component).
        self.null_mean = m

        sigma = properties.get("sub_gaussian_param")
        if sigma is not None:
            families.append(_sub_gaussian_family(float(sigma), gap))  # type: ignore[arg-type]

        if variance is not None:
            families.append(_catoni_family(2.0, variance, gap))
        low_moment = low_moment_bound(properties)
        if low_moment is not None:
            families.append(_catoni_family(low_moment[0], low_moment[1], gap))

        self._families = families
        log_family_weight = -math.log(len(families)) if families else 0.0
        self._log_weights = [f.log_weights + log_family_weight for f in families]
        self._log_wealth = [np.zeros(len(f.lambdas)) for f in families]

    def update(self, x: np.ndarray) -> np.ndarray:
        """Consume a chunk of samples; return the running log e-value.

        The returned array has one entry per sample of the chunk (the value
        of the e-process after that sample).
        """
        y = self.sign * (np.asarray(x, dtype=np.float64) - self.null_mean)
        n = len(y)
        if n == 0:
            return np.zeros(0)
        if self._degenerate:
            hit = np.logical_or.accumulate(y > 0.0) | self._refuted
            self._refuted = bool(hit[-1])
            out = np.where(hit, np.inf, 0.0)
        elif not self._families:
            out = np.zeros(n)
        else:
            columns = []
            with np.errstate(divide="ignore"):
                for i, family in enumerate(self._families):
                    # Fold the carried wealth into the first increment so the
                    # additions happen in the same order however the stream
                    # is split into chunks (bit-for-bit identical results).
                    cumulative = family.increments(y)
                    cumulative[0] += self._log_wealth[i]
                    np.cumsum(cumulative, axis=0, out=cumulative)
                    self._log_wealth[i] = cumulative[-1].copy()
                    columns.append(cumulative + self._log_weights[i])
                stacked = columns[0] if len(columns) == 1 else np.concatenate(columns, axis=1)
                out = _logsumexp_rows(stacked)
        self.log_value = float(out[-1])
        return out


def _logsumexp_rows(a: np.ndarray) -> np.ndarray:
    """Row-wise log-sum-exp that tolerates ``-inf`` entries.

    A row of all ``-inf`` yields ``-inf`` (``log(0)``); callers silence the
    resulting divide warning.
    """
    peak = a.max(axis=1)
    safe_peak = np.where(np.isfinite(peak), peak, 0.0)
    return safe_peak + np.log(np.exp(a - safe_peak[:, None]).sum(axis=1))


def _support(config: TestConfig) -> tuple[float, float]:
    """The declared range of the samples (infinite when none is declared)."""
    if config.bounds is None:
        return -math.inf, math.inf
    return float(config.bounds[0]), float(config.bounds[1])


def bad_regions(config: TestConfig) -> list[tuple[float, int]]:
    """Boundaries of the BAD region(s) rejected to declare an early pass.

    Each entry is ``(m, sign)``: ``sign=+1`` denotes the region
    ``mean <= m`` and ``sign=-1`` the region ``mean >= m``.  The boundary is
    ``expected -/+ 2 tol``, moved towards the decision threshold
    ``expected -/+ tol`` where necessary so that it is no closer to the edge
    of the declared support than to that threshold::

        upper boundary = min(expected + 2 tol, midpoint(expected + tol, b))

    (and the mirror image below).  Without this, a BAD region touching the
    edge would be refuted by a single sample short of the bound, and the
    test would pass on no evidence to speak of.  The adjustment makes the
    tested region larger, so an early pass still certifies that the mean is
    not ``2 tol`` off -- and a little more.  A region lying entirely outside
    the support (``expected + tol >= b``) contains no distribution and is
    left alone: the first sample disposes of it.
    """
    mu0, tol = config.expected, config.tol
    a, b = _support(config)
    regions: list[tuple[float, int]] = []
    if config.side in ("two-sided", "greater"):
        lo, threshold = mu0 - 2.0 * tol, mu0 - tol
        if threshold > a:
            lo = max(lo, (a + threshold) / 2.0)
        regions.append((lo, 1))
    if config.side in ("two-sided", "less"):
        hi, threshold = mu0 + 2.0 * tol, mu0 + tol
        if threshold < b:
            hi = min(hi, (b + threshold) / 2.0)
        regions.append((hi, -1))
    return regions


def ok_nulls(config: TestConfig) -> list[tuple[float, int]]:
    """One-sided hypotheses rejected to declare an early failure.

    One entry per BAD region, in the order of :func:`bad_regions`, with the
    same ``(m, sign)`` convention: to fail in the direction of a region the
    test rejects the half of OK facing away from it, ``mean >= expected``
    (``sign=-1``) for a failure from below and ``mean <= expected``
    (``sign=+1``) for a failure from above.

    When ``expected`` lies within ``tol`` of the edge of the support behind
    that hypothesis, the hypothesis is widened to the midpoint between the
    edge and the decision threshold::

        failure from above rejects  mean <= max(expected, midpoint(a, expected + tol))

    Otherwise ``expected == a`` would make "mean <= expected" collapse to
    "every sample equals a", which one stray sample refutes.  Widening the
    hypothesis keeps the false-failure guarantee (it now covers every mean
    up to the midpoint) and requires real evidence that the mean is beyond
    the tolerance before the test fails.
    """
    mu0, tol = config.expected, config.tol
    a, b = _support(config)
    nulls: list[tuple[float, int]] = []
    if config.side in ("two-sided", "greater"):
        nulls.append((min(mu0, (b + (mu0 - tol)) / 2.0), -1))
    if config.side in ("two-sided", "less"):
        nulls.append((max(mu0, (a + (mu0 + tol)) / 2.0), 1))
    return nulls


def passes_tolerance_rule(estimate: np.ndarray | float, config: TestConfig) -> np.ndarray:
    """The fixed-*n* decision rule: is *estimate* within tolerance of expected?"""
    est = np.asarray(estimate, dtype=np.float64)
    if config.side == "two-sided":
        return np.abs(est - config.expected) < config.tol
    if config.side == "greater":
        return est > config.expected - config.tol
    return est < config.expected + config.tol


class SequentialTest:
    """Sequential decision procedure for one stochastic test.

    Parameters
    ----------
    config:
        The validated test configuration.
    properties:
        Declared distributional properties (plus ``variance_tuned`` if any).
    alpha:
        Budget for a false FAIL spent by this sequential stage.
    beta:
        Budget for a false PASS spent by this sequential stage.
    """

    def __init__(
        self,
        config: TestConfig,
        properties: dict[str, object],
        alpha: float,
        beta: float,
    ) -> None:
        self._config = config
        mu0, tol = config.expected, config.tol
        regions = bad_regions(config)
        self._pass: list[OneSidedEProcess | None] = []
        self._fail: list[OneSidedEProcess] = []
        for (bad, sign), (ok, ok_sign) in zip(regions, ok_nulls(config), strict=True):
            # Rejecting "the mean is in this BAD region", designed for a
            # mean at the expected value ...
            self._pass.append(OneSidedEProcess(bad, sign, max(abs(mu0 - bad), tol), properties))
            # ... versus rejecting OK in the direction of that region,
            # designed for a mean 2 tol off.
            far = mu0 - sign * 2.0 * tol
            self._fail.append(OneSidedEProcess(ok, ok_sign, max(abs(far - ok), tol), properties))
        # A two-sided OK hypothesis is rejected through the average of the
        # two one-sided e-processes (itself an e-process for mean == mu0).
        self._fail_offset = math.log(len(self._fail))
        self._fail_threshold = math.log(1.0 / alpha) + _THRESHOLD_MARGIN
        self._pass_threshold = math.log(1.0 / beta) + _THRESHOLD_MARGIN
        self._ok_rejected = False
        self.n = 0
        self._sum = 0.0
        #: Largest log-evidence seen so far against OK / against each BAD region.
        self.fail_log_evidence = 0.0
        self.pass_log_evidence = [0.0] * len(regions)

    @property
    def mean(self) -> float:
        """Running mean of the samples consumed so far."""
        return self._sum / self.n if self.n else float("nan")

    def update(self, x: np.ndarray) -> tuple[str | None, int]:
        """Feed a chunk of new samples.

        Returns ``(decision, used)`` where *decision* is ``"pass"``,
        ``"fail"`` or ``None`` and *used* is the number of samples of this
        chunk consumed up to and including the deciding one (``len(x)`` when
        undecided).  The decision is taken at the first sample at which a
        stopping condition holds, so it does not depend on how the stream is
        split into chunks.
        """
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        if n == 0:
            return None, 0

        # Carry the running sum into the first term so that the additions
        # happen in the same order however the stream is split into chunks.
        running_sum = x.copy()
        running_sum[0] += self._sum
        np.cumsum(running_sum, out=running_sum)
        running_mean = running_sum / (self.n + np.arange(1, n + 1))
        rule = passes_tolerance_rule(running_mean, self._config)

        # OK rejected by sample i?  (Rejections are sticky: Ville's
        # inequality bounds the probability of *ever* crossing.)
        if self._ok_rejected:
            ok_rejected = np.ones(n, dtype=bool)
        else:
            logs = [e.update(x) for e in self._fail]
            fail_log = logs[0] if len(logs) == 1 else np.logaddexp(logs[0], logs[1])
            fail_log = fail_log - self._fail_offset
            self.fail_log_evidence = max(self.fail_log_evidence, float(np.max(fail_log)))
            ok_rejected = np.logical_or.accumulate(fail_log >= self._fail_threshold)

        # Every BAD region rejected by sample i?
        bad_rejected = np.ones(n, dtype=bool)
        for i, eproc in enumerate(self._pass):
            if eproc is None:  # rejected in an earlier chunk
                continue
            log_e = eproc.update(x)
            self.pass_log_evidence[i] = max(self.pass_log_evidence[i], float(np.max(log_e)))
            crossed = np.logical_or.accumulate(log_e >= self._pass_threshold)
            bad_rejected &= crossed
            if crossed[-1]:
                self._pass[i] = None

        stop_pass = bad_rejected & rule
        stop_fail = ok_rejected & ~rule
        stop = stop_pass | stop_fail
        if not stop.any():
            self._ok_rejected = bool(ok_rejected[-1])
            self._sum = float(running_sum[-1])
            self.n += n
            return None, n
        first = int(np.argmax(stop))
        self._sum = float(running_sum[first])
        self.n += first + 1
        return ("pass" if stop_pass[first] else "fail"), first + 1
