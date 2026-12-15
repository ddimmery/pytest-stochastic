"""Tests for the sequential (anytime-valid) testing engine.

The validity of early stopping rests on one property: every e-process is a
non-negative supermartingale under its null hypothesis.  Simulation can only
check that loosely, so the core tests here verify it *exactly*: for discrete
distributions the one-step expectation ``E[exp(g(X))]`` is a finite sum, and
it must not exceed 1 for any distribution satisfying the declared property.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pytest

from pytest_stochastic.sequential import (
    OneSidedEProcess,
    SequentialTest,
    bad_regions,
    ok_nulls,
    passes_tolerance_rule,
)
from pytest_stochastic.types import TestConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _one_step_expectation(make_process, support: np.ndarray, probs: np.ndarray) -> float:
    """Exact ``E[E_1]`` of a fresh e-process after one draw from a discrete law."""
    values = [math.exp(make_process().update(np.array([x]))[0]) for x in support]
    return float(np.dot(probs, values))


def _component_expectations(process: OneSidedEProcess, support, probs) -> np.ndarray:
    """Exact ``E[exp(g_j(X))]`` for every mixture component *j* separately."""
    y = process.sign * (np.asarray(support, dtype=np.float64) - process.null_mean)
    with np.errstate(divide="ignore"):  # a bankrupt bet is log(0), by design
        out = [probs @ np.exp(family.increments(y)) for family in process._families]
    return np.concatenate(out)


def _random_discrete(rng: np.random.Generator, lo: float, hi: float, k: int = 5):
    support = rng.uniform(lo, hi, size=k)
    # Dirichlet with small concentration puts mass on few atoms: skewed,
    # near-degenerate laws are where a wrong bound would break first.
    probs = rng.dirichlet(np.full(k, rng.choice([0.2, 1.0, 5.0])))
    return support, probs


def _config(**kwargs) -> TestConfig:
    base: dict[str, Any] = {
        "expected": 0.5,
        "tol": 0.05,
        "failure_prob": 1e-6,
        "side": "two-sided",
    }
    base.update(kwargs)
    return TestConfig(**base)


# ---------------------------------------------------------------------------
# Exact supermartingale checks
# ---------------------------------------------------------------------------


class TestSupermartingaleProperty:
    """E[exp(g)] <= 1 under the null, for every component and the mixture."""

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("null_mean", [0.02, 0.3, 0.5, 0.97])
    def test_betting_bounded(self, sign, null_mean):
        rng = np.random.default_rng(1)
        props = {"bounds": (0.0, 1.0)}
        for _ in range(200):
            support, probs = _random_discrete(rng, 0.0, 1.0)
            mean = probs @ support
            # Orient so the law satisfies the null (mean on the null's side).
            if sign * (mean - null_mean) > 0:
                support = 1.0 - support
                mean = 1.0 - mean
            if sign * (mean - null_mean) > 0:
                continue
            process = OneSidedEProcess(null_mean, sign, 0.05, props)
            assert np.all(_component_expectations(process, support, probs) <= 1 + 1e-12)

    def test_betting_extreme_two_point_laws(self):
        """Mass on the endpoints is the worst case for a bounded variable."""
        props = {"bounds": (-2.0, 3.0)}
        for null_mean in (-1.9, 0.0, 1.0, 2.9):
            p_hi = (null_mean + 2.0) / 5.0  # two-point law with mean == null
            support, probs = np.array([-2.0, 3.0]), np.array([1 - p_hi, p_hi])
            for sign in (1, -1):
                process = OneSidedEProcess(null_mean, sign, 0.1, props)
                expectations = _component_expectations(process, support, probs)
                # At the boundary of the null the betting process is a martingale.
                np.testing.assert_allclose(expectations, 1.0, atol=1e-12)

    def test_betting_never_goes_negative(self):
        """The largest bet must leave non-negative capital at the worst sample."""
        process = OneSidedEProcess(0.9, 1, 0.05, {"bounds": (0.0, 1.0)})
        log_e = process.update(np.zeros(5))
        assert np.all(np.isfinite(log_e) | (log_e == -np.inf))
        assert not np.any(np.isnan(log_e))

    @pytest.mark.parametrize("sign", [1, -1])
    def test_sub_gaussian(self, sign):
        """Laws on [-1, 1] are 1-sub-Gaussian about their mean (Hoeffding's lemma)."""
        rng = np.random.default_rng(2)
        props = {"sub_gaussian_param": 1.0}
        for _ in range(200):
            support, probs = _random_discrete(rng, -1.0, 1.0)
            mean = probs @ support
            # Null boundary at or beyond the true mean, on the null's side.
            null_mean = mean + sign * rng.uniform(0.0, 0.5)
            process = OneSidedEProcess(null_mean, sign, rng.uniform(0.01, 2.0), props)
            assert np.all(_component_expectations(process, support, probs) <= 1 + 1e-12)

    def test_sub_gaussian_rademacher_is_tight_but_valid(self):
        """Rademacher has sub-Gaussian parameter exactly 1: cosh(l) <= exp(l^2/2)."""
        support, probs = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
        for gap in (0.01, 0.3, 1.0, 5.0):
            process = OneSidedEProcess(0.0, 1, gap, {"sub_gaussian_param": 1.0})
            assert np.all(_component_expectations(process, support, probs) <= 1 + 1e-12)

    @pytest.mark.parametrize("sign", [1, -1])
    def test_catoni_variance(self, sign):
        rng = np.random.default_rng(3)
        for _ in range(300):
            support, probs = _random_discrete(rng, -10.0, 10.0, k=6)
            mean = probs @ support
            variance = probs @ (support - mean) ** 2
            null_mean = mean + sign * rng.choice([0.0, rng.uniform(0.0, 5.0)])
            # Declared bound is tight (== variance) half of the time.
            declared = variance * rng.choice([1.0, 1.5])
            process = OneSidedEProcess(
                null_mean, sign, rng.uniform(0.01, 3.0), {"variance": declared}
            )
            assert np.all(_component_expectations(process, support, probs) <= 1 + 1e-12)

    @pytest.mark.parametrize("p", [1.05, 1.3, 1.5, 1.9])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_catoni_low_moment(self, p, sign):
        rng = np.random.default_rng(4)
        for _ in range(200):
            # Heavy-ish atoms: a rare far-out point dominates the p-th moment.
            support, probs = _random_discrete(rng, -1.0, 1.0, k=6)
            support = np.sign(support) * np.abs(support) ** rng.choice([1.0, 0.2]) * 30.0
            mean = probs @ support
            moment = probs @ np.abs(support - mean) ** p
            null_mean = mean + sign * rng.choice([0.0, rng.uniform(0.0, 5.0)])
            process = OneSidedEProcess(
                null_mean, sign, rng.uniform(0.05, 3.0), {"moment_bound": (p, moment)}
            )
            assert np.all(_component_expectations(process, support, probs) <= 1 + 1e-12)

    @pytest.mark.parametrize("p", [1.01, 1.2, 1.5, 1.8, 2.0])
    def test_catoni_influence_function_inequality(self, p):
        """exp(phi_p(u)) <= 1 + u + |u|^p / p for every real u -- the pointwise
        fact the Catoni supermartingale is built on -- and phi_p is
        non-decreasing (which extends validity from mean == m to mean <= m)."""
        process = OneSidedEProcess(0.0, 1, 1.0, {"moment_bound": (p, 1.0)})
        family = process._families[0]
        lam, penalty = family.lambdas[0], family.penalty[0]
        u = np.concatenate([-np.logspace(-8, 4, 2000)[::-1], [0.0], np.logspace(-8, 4, 2000)])
        phi = family.increments(u / lam)[:, 0] + penalty
        bound = 1.0 + u + np.abs(u) ** p / p
        assert np.all(np.exp(phi) <= bound * (1 + 1e-12) + 1e-15)
        assert np.all(np.diff(phi) >= 0)

    @pytest.mark.parametrize(
        "props",
        [
            {"bounds": (0.0, 1.0)},
            {"bounds": (0.0, 1.0), "variance": 0.05},
            {"bounds": (0.0, 1.0), "sub_gaussian_param": 0.5},
            {"bounds": (0.0, 1.0), "variance": 0.25, "moment_bound": (1.5, 0.2)},
            {"bounds": (0.0, 1.0), "variance_tuned": 0.08},
        ],
    )
    def test_full_mixture_is_a_supermartingale(self, props):
        """The mixture over all families and bets starts at 1 and has
        one-step expectation <= 1 under the null."""
        rng = np.random.default_rng(5)
        variance_cap = min(
            (float(v) for k, v in props.items() if k.startswith("variance")), default=math.inf
        )
        checked = 0
        while checked < 60:
            support, probs = _random_discrete(rng, 0.0, 1.0)
            mean = float(probs @ support)
            # Keep only laws that satisfy every declared property.
            if probs @ (support - mean) ** 2 > variance_cap:
                continue
            if "moment_bound" in props and probs @ np.abs(support - mean) ** 1.5 > 0.2:
                continue
            null_mean = min(1.0, mean + rng.choice([0.0, 0.1]))

            def make(null_mean=null_mean):
                return OneSidedEProcess(null_mean, 1, 0.05, props)

            assert _one_step_expectation(make, support, probs) <= 1 + 1e-12
            checked += 1

    def test_multi_step_expectation_by_enumeration(self):
        """E[E_3] <= 1 by enumerating all 3-sample paths of a 3-point law."""
        support = np.array([0.0, 0.4, 1.0])
        probs = np.array([0.5, 0.3, 0.2])  # mean 0.32
        props = {"bounds": (0.0, 1.0), "variance": 0.2}
        total = 0.0
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    process = OneSidedEProcess(0.32, 1, 0.1, props)
                    log_e = process.update(support[[i, j, k]])
                    total += probs[i] * probs[j] * probs[k] * math.exp(log_e[-1])
        assert total <= 1 + 1e-12


# ---------------------------------------------------------------------------
# E-process mechanics
# ---------------------------------------------------------------------------


class TestOneSidedEProcess:
    def test_starts_at_one(self):
        process = OneSidedEProcess(0.5, 1, 0.1, {"bounds": (0.0, 1.0)})
        assert process.log_value == 0.0
        assert len(process.update(np.zeros(0))) == 0
        assert process.log_value == 0.0

    def test_evidence_grows_against_a_false_null(self):
        rng = np.random.default_rng(0)
        process = OneSidedEProcess(0.4, 1, 0.1, {"bounds": (0.0, 1.0)})
        log_e = process.update(rng.uniform(0.3, 0.9, size=500))  # mean 0.6 > 0.4
        assert log_e[-1] > 20

    def test_evidence_stays_low_under_the_null(self):
        rng = np.random.default_rng(0)
        process = OneSidedEProcess(0.6, 1, 0.1, {"bounds": (0.0, 1.0)})
        log_e = process.update(rng.uniform(0.0, 1.0, size=2000))  # mean 0.5 < 0.6
        assert np.max(log_e) < math.log(100)

    def test_chunking_does_not_change_the_path(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0.1, 1.0, size=300)
        props = {"sub_gaussian_param": 1.0, "variance": 1.0}
        whole = OneSidedEProcess(0.0, 1, 0.1, props).update(x)
        pieces = OneSidedEProcess(0.0, 1, 0.1, props)
        parts = [pieces.update(chunk) for chunk in np.split(x, [1, 2, 10, 137])]
        # Bit-for-bit: a verdict that sits exactly on a threshold must not
        # depend on how the stream happened to be batched.
        np.testing.assert_array_equal(np.concatenate(parts), whole)

    @pytest.mark.parametrize(
        "props",
        [
            {"bounds": (0.0, 1.0)},
            {"bounds": (0.0, 1.0), "variance": 0.05},
            {"moment_bound": (1.5, 1)},
        ],
    )
    def test_chunking_is_exact_on_decimal_data(self, props):
        """Decimal-valued samples make rounding ties common: partial sums
        must be accumulated in stream order whatever the chunking."""
        rng = np.random.default_rng(3)
        x = rng.integers(0, 11, size=500) / 10
        whole = OneSidedEProcess(0.3, 1, 0.1, props).update(x)
        for size in (1, 3, 17):
            pieces = OneSidedEProcess(0.3, 1, 0.1, props)
            parts = [pieces.update(x[i : i + size]) for i in range(0, len(x), size)]
            np.testing.assert_array_equal(np.concatenate(parts), whole)

    def test_null_on_the_support_edge_is_refuted_by_one_sample(self):
        """H: mean <= 0 with X in [0, 1] forces X == 0 a.s."""
        process = OneSidedEProcess(0.0, 1, 0.1, {"bounds": (0.0, 1.0)})
        np.testing.assert_array_equal(process.update(np.zeros(4)), 0.0)
        log_e = process.update(np.array([0.0, 0.3, 0.0]))
        np.testing.assert_array_equal(log_e, [0.0, np.inf, np.inf])
        # The refutation is permanent.
        assert process.update(np.zeros(2))[-1] == np.inf

    @pytest.mark.parametrize(
        ("bounds", "null_mean"),
        [
            ((0.0, 1.0), 1e-13),  # a hair inside a unit range
            ((0.0, 1e-11), 1e-13),  # a tiny range: 1% of the way in
            ((2e9, 2e9 + 10.0), 2e9 + 0.001),  # a large offset
        ],
    )
    def test_null_near_the_edge_is_not_moved_onto_it(self, bounds, null_mean):
        """H: mean <= m with m just inside the support is a real hypothesis.
        Treating it as "mean <= a" would let one sample refute it -- with
        probability far above the budget when the mean really is m."""
        a, b = bounds
        process = OneSidedEProcess(null_mean, 1, (b - a) / 10, {"bounds": bounds})
        assert process.null_mean == null_mean
        # Exact one-step check for the extreme law on {a, b} with mean m.
        q = (null_mean - a) / (b - a)
        fresh = lambda: OneSidedEProcess(null_mean, 1, (b - a) / 10, {"bounds": bounds})  # noqa: E731
        expectation = _one_step_expectation(fresh, np.array([a, b]), np.array([1 - q, q]))
        assert expectation <= 1.0 + 1e-9
        # ... and the top of the range is strong but finite evidence.
        assert 0.0 < process.update(np.array([b]))[0] < np.inf

    def test_denormal_distance_from_the_edge(self):
        with np.errstate(all="raise", under="ignore"):
            process = OneSidedEProcess(5e-324, 1, 0.1, {"bounds": (0.0, 1.0)})
            log_e = process.update(np.array([0.0, 0.5]))
        assert not np.isnan(log_e).any()

    def test_huge_samples_do_not_overflow(self):
        """An absurd outlier is overwhelming evidence, not a NaN."""
        props = {"variance": 1.0, "moment_bound": (1.5, 1.0), "sub_gaussian_param": 1.0}
        x = np.array([0.1, 1e200, -0.3, -1e200, 1e300])
        with np.errstate(all="raise", under="ignore"):
            log_e = OneSidedEProcess(0.0, 1, 0.1, props).update(x)
        assert np.isfinite(log_e).all()
        assert log_e[1] > 100 and log_e[3] < log_e[2]

    def test_huge_argument_matches_the_plain_formula(self):
        """The overflow-safe branch is the same function, not an approximation."""
        from pytest_stochastic.sequential import _log1p_poly_large

        au = np.array([0.0, 0.5, 3.0, 1e120, 1e150])
        for p in (2.0, 1.5, 1.01):
            np.testing.assert_allclose(
                _log1p_poly_large(au, p), np.log1p(au + au**p / p), rtol=1e-14
            )

    def test_hypothesis_implied_by_bounds_is_never_refuted(self):
        """H: mean <= 1.5 with X in [0, 1] is certain; no evidence can exist."""
        process = OneSidedEProcess(1.5, 1, 0.1, {"bounds": (0.0, 1.0)})
        np.testing.assert_array_equal(process.update(np.ones(50)), 0.0)

    def test_bet_grid_reaches_the_cap_and_covers_low_variance(self):
        process = OneSidedEProcess(0.9, 1, 0.01, {"bounds": (0.0, 1.0)})
        lambdas = process._families[0].lambdas
        assert lambdas[-1] == pytest.approx(1 / 0.9)
        assert np.all(np.diff(lambdas) > 0)
        assert 2 <= len(lambdas) <= 12

    def test_declared_variance_narrows_the_bet_grid(self):
        wide = OneSidedEProcess(0.5, 1, 0.05, {"bounds": (0.0, 1.0)})
        narrow = OneSidedEProcess(0.5, 1, 0.05, {"bounds": (0.0, 1.0), "variance": 0.01})
        assert narrow._families[0].lambdas[0] > wide._families[0].lambdas[0]

    def test_invalid_arguments(self):
        with pytest.raises(ValueError, match="sign"):
            OneSidedEProcess(0.0, 0, 0.1, {"bounds": (0.0, 1.0)})
        with pytest.raises(ValueError, match="gap"):
            OneSidedEProcess(0.0, 1, 0.0, {"bounds": (0.0, 1.0)})


# ---------------------------------------------------------------------------
# Hypotheses
# ---------------------------------------------------------------------------


class TestBadRegions:
    def test_two_sided(self):
        regions = bad_regions(_config(expected=0.5, tol=0.05, bounds=(0.0, 1.0)))
        assert regions == [(pytest.approx(0.4), 1), (pytest.approx(0.6), -1)]

    def test_one_sided(self):
        assert bad_regions(_config(side="greater")) == [(pytest.approx(0.4), 1)]
        assert bad_regions(_config(side="less")) == [(pytest.approx(0.6), -1)]

    def test_without_bounds(self):
        regions = bad_regions(_config(expected=0.0, tol=1.0, variance=1.0))
        assert regions == [(-2.0, 1), (2.0, -1)]

    def test_boundary_outside_support_is_pulled_back(self):
        """expected + 2 tol = 1.03 > 1 leaves nothing to reject there, so the
        region grows to start halfway between the threshold and the bound."""
        regions = bad_regions(_config(expected=0.95, tol=0.04, bounds=(0.0, 1.0)))
        assert regions[0] == (pytest.approx(0.87), 1)
        assert regions[1] == (pytest.approx((1.0 + 0.99) / 2), -1)

    def test_no_pull_back_when_threshold_is_outside_too(self):
        """If even expected + tol is beyond the bound, the estimate can never
        fail on that side and the region is genuinely empty."""
        regions = bad_regions(_config(expected=0.98, tol=0.04, bounds=(0.0, 1.0)))
        assert regions[1] == (pytest.approx(1.06), -1)

    def test_pulled_back_region_contains_the_original(self):
        for expected, tol in [(0.9, 0.06), (0.1, 0.07), (0.5, 0.26)]:
            config = _config(expected=expected, tol=tol, bounds=(0.0, 1.0))
            (lo, _), (hi, _) = bad_regions(config)
            assert lo >= expected - 2 * tol - 1e-15
            assert hi <= expected + 2 * tol + 1e-15
            # ... and never reaches into the region where the rule passes.
            assert lo <= expected - tol or lo <= 0.0
            assert hi >= expected + tol or hi >= 1.0

    def test_boundary_on_the_edge_is_pulled_back(self):
        """expected + 2 tol == b exactly: "mean >= b" would be refuted by a
        single sample below b."""
        regions = bad_regions(_config(expected=0.9, tol=0.05, bounds=(0.0, 1.0)))
        assert regions[1] == (pytest.approx(0.975), -1)
        regions = bad_regions(_config(expected=0.02, tol=0.01, bounds=(0.0, 1.0)))
        assert regions[0] == (pytest.approx(0.005), 1)

    def test_boundary_never_hugs_the_edge(self):
        """The boundary keeps at least as far from the edge as from the
        decision threshold, so no hypothesis is (nearly) degenerate."""
        rng = np.random.default_rng(0)
        for _ in range(500):
            a, width = rng.normal(0, 5), rng.uniform(0.1, 10)
            b = a + width
            expected = rng.uniform(a, b)
            tol = rng.uniform(0.001, 0.6) * width
            config = _config(expected=expected, tol=tol, bounds=(a, b))
            (lo, _), (hi, _) = bad_regions(config)
            if expected - tol > a:
                assert lo - a >= ((expected - tol) - lo) * (1 - 1e-9) > 0
            if expected + tol < b:
                assert b - hi >= (hi - (expected + tol)) * (1 - 1e-9) > 0

    def test_boundary_is_continuous_in_the_tolerance(self):
        """No jump as expected + 2 tol crosses the bound."""
        his = [
            bad_regions(_config(expected=0.9, tol=tol, bounds=(0.0, 1.0)))[1][0]
            for tol in (0.05 - 1e-9, 0.05, 0.05 + 1e-9)
        ]
        assert max(his) - min(his) < 1e-8


class TestOkNulls:
    def test_interior_expected_is_tested_as_is(self):
        config = _config(expected=0.5, tol=0.05, bounds=(0.0, 1.0))
        assert ok_nulls(config) == [(0.5, -1), (0.5, 1)]
        assert ok_nulls(_config(side="greater")) == [(0.5, -1)]
        assert ok_nulls(_config(side="less")) == [(0.5, 1)]

    def test_without_bounds(self):
        assert ok_nulls(_config(expected=0.0, tol=1.0, variance=1.0)) == [(0.0, -1), (0.0, 1)]

    def test_aligned_with_bad_regions(self):
        """Entry i is the hypothesis rejected to fail towards BAD region i."""
        for side in ("two-sided", "greater", "less"):
            config = _config(side=side, bounds=(0.0, 1.0))
            regions, nulls = bad_regions(config), ok_nulls(config)
            assert [sign for _, sign in nulls] == [-sign for _, sign in regions]

    def test_expected_on_the_lower_edge(self):
        """ "mean <= 0" on [0, 1] would mean "always 0"; the hypothesis is
        widened halfway to the threshold."""
        config = _config(expected=0.0, tol=0.01, bounds=(0.0, 1.0))
        assert ok_nulls(config) == [(0.0, -1), (pytest.approx(0.005), 1)]

    def test_expected_on_the_upper_edge(self):
        config = _config(expected=1.0, tol=0.05, bounds=(0.0, 1.0))
        assert ok_nulls(config) == [(pytest.approx(0.975), -1), (1.0, 1)]

    def test_expected_within_tol_of_the_edge(self):
        config = _config(expected=0.004, tol=0.01, bounds=(0.0, 1.0), side="less")
        assert ok_nulls(config) == [(pytest.approx(0.007), 1)]

    def test_widened_null_contains_the_claim_and_stops_short_of_the_threshold(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            a, width = rng.normal(0, 5), rng.uniform(0.1, 10)
            b = a + width
            expected = rng.choice([a, b, rng.uniform(a, b)])
            tol = rng.uniform(0.001, 0.6) * width
            config = _config(expected=expected, tol=tol, bounds=(a, b))
            (down, _), (up, _) = ok_nulls(config)
            assert expected - tol < down <= expected <= up < expected + tol
            # At least as far from the edge behind it as from the threshold.
            assert b - down >= (down - (expected - tol)) * (1 - 1e-9)
            assert up - a >= ((expected + tol) - up) * (1 - 1e-9)


class TestToleranceRule:
    def test_two_sided(self):
        config = _config(expected=0.5, tol=0.25)  # exactly representable
        result = passes_tolerance_rule(np.array([0.2, 0.25, 0.3, 0.7, 0.75, 0.8]), config)
        # The rule is strict: an estimate exactly tol away does not pass.
        np.testing.assert_array_equal(result, [False, False, True, True, False, False])

    def test_greater(self):
        config = _config(expected=0.5, tol=0.05, side="greater")
        np.testing.assert_array_equal(
            passes_tolerance_rule(np.array([0.44, 0.46, 9.0]), config), [False, True, True]
        )

    def test_less(self):
        config = _config(expected=0.5, tol=0.05, side="less")
        np.testing.assert_array_equal(
            passes_tolerance_rule(np.array([-9.0, 0.54, 0.56]), config), [True, True, False]
        )


# ---------------------------------------------------------------------------
# The sequential decision procedure
# ---------------------------------------------------------------------------


def _run(test: SequentialTest, x: np.ndarray, chunk: int | None = None):
    """Feed *x* (optionally in chunks); return (decision, total samples used)."""
    if chunk is None:
        return test.update(x)
    used_total = 0
    for start in range(0, len(x), chunk):
        decision, used = test.update(x[start : start + chunk])
        used_total += used
        if decision is not None:
            return decision, used_total
    return None, used_total


class TestSequentialTest:
    PROPS: ClassVar[dict[str, object]] = {"bounds": (0.0, 1.0)}

    def _test(self, alpha=1e-6, beta=1e-3, **config_kwargs):
        config = _config(bounds=(0.0, 1.0), **config_kwargs)
        return SequentialTest(config, self.PROPS, alpha, beta)

    def test_passes_early_when_the_mean_is_right(self):
        rng = np.random.default_rng(0)
        test = self._test()
        decision, used = test.update(rng.uniform(0.3, 0.7, size=5000))
        assert decision == "pass"
        assert used < 500
        assert test.n == used
        assert abs(test.mean - 0.5) < 0.05

    def test_fails_early_when_the_mean_is_wrong(self):
        rng = np.random.default_rng(0)
        test = self._test()
        decision, used = test.update(rng.uniform(0.5, 1.0, size=5000))  # mean 0.75
        assert decision == "fail"
        assert used < 500
        assert abs(test.mean - 0.5) >= 0.05

    def test_undecided_stream_consumes_everything(self):
        test = self._test()
        decision, used = test.update(np.full(10, 0.5))
        assert decision is None
        assert used == 10
        assert test.n == 10
        assert test.mean == 0.5

    def test_empty_chunk(self):
        test = self._test()
        assert test.update(np.zeros(0)) == (None, 0)
        assert math.isnan(test.mean)

    @pytest.mark.parametrize("chunk", [1, 2, 7, 64, 1000])
    @pytest.mark.parametrize("loc", [0.5, 0.53, 0.58, 0.7])
    def test_decision_is_independent_of_chunking(self, chunk, loc):
        rng = np.random.default_rng(11)
        x = np.clip(rng.normal(loc, 0.2, size=6000), 0.0, 1.0)
        reference = _run(self._test(), x)
        assert _run(self._test(), x, chunk=chunk) == reference

    def test_decision_always_agrees_with_the_tolerance_rule(self):
        """Whatever the stream, an early verdict is the rule's verdict at
        the stopping time -- so the indifference zone behaves like fixed n."""
        rng = np.random.default_rng(12)
        for loc in np.linspace(0.3, 0.7, 41):
            config = _config(bounds=(0.0, 1.0))
            test = SequentialTest(config, self.PROPS, 1e-3, 1e-3)
            x = np.clip(rng.normal(loc, 0.15, size=4000), 0.0, 1.0)
            decision, used = test.update(x)
            if decision is None:
                continue
            rule = bool(passes_tolerance_rule(float(np.mean(x[:used])), config))
            assert (decision == "pass") == rule

    def test_no_pass_without_evidence(self):
        """A handful of on-target samples cannot certify anything at 1e-3."""
        test = self._test()
        decision, _ = test.update(np.full(5, 0.5))
        assert decision is None

    def test_pass_needs_every_bad_region_rejected(self):
        """One-sided data can rule out only one side of a two-sided claim."""
        test = self._test(alpha=1e-12)
        decision, _ = test.update(np.full(3, 1.0))
        assert decision is None
        assert test.pass_log_evidence[0] > test.pass_log_evidence[1]

    def test_one_sided_greater(self):
        rng = np.random.default_rng(3)
        config = _config(expected=0.9, tol=0.05, side="greater", bounds=(0.0, 1.0))
        good = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        assert good.update((rng.random(4000) < 0.95).astype(float))[0] == "pass"
        bad = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        assert bad.update((rng.random(4000) < 0.7).astype(float))[0] == "fail"
        # Far better than claimed is still a pass for a one-sided test.
        great = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        assert great.update(np.ones(4000))[0] == "pass"

    def test_one_sided_less(self):
        rng = np.random.default_rng(4)
        config = _config(expected=0.1, tol=0.05, side="less", bounds=(0.0, 1.0))
        good = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        assert good.update((rng.random(4000) < 0.05).astype(float))[0] == "pass"
        bad = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        assert bad.update((rng.random(4000) < 0.3).astype(float))[0] == "fail"

    def test_stricter_budgets_need_more_samples(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(0.0, 1.0, size=20000)
        loose = self._test(alpha=1e-2, beta=1e-2).update(x)
        strict = self._test(alpha=1e-10, beta=1e-10).update(x)
        assert loose[0] == strict[0] == "pass"
        assert loose[1] < strict[1]

    def test_low_variance_data_stops_sooner(self):
        """The betting process adapts to the variance it observes."""
        rng = np.random.default_rng(6)
        tight = self._test().update(np.clip(rng.normal(0.5, 0.02, size=5000), 0, 1))
        wide = self._test().update((rng.random(5000) < 0.5).astype(float))
        assert tight[0] == wide[0] == "pass"
        assert tight[1] < wide[1] / 3

    def test_rejection_of_ok_is_sticky(self):
        """Once OK is rejected the test fails at the first moment the rule
        agrees, even if the evidence process has since decayed."""
        test = self._test(alpha=1e-3)
        burst = np.ones(60)  # overwhelming evidence that the mean is not 0.5
        decision, used = test.update(burst)
        assert decision == "fail"
        assert used < 60

    def test_evidence_is_tracked(self):
        rng = np.random.default_rng(8)
        test = self._test()
        test.update(rng.uniform(0.4, 0.6, size=50))
        assert all(e > 0 for e in test.pass_log_evidence)
        assert test.fail_log_evidence < math.log(1e6)

    @pytest.mark.parametrize(
        "props",
        [
            {"sub_gaussian_param": 1.0},
            {"variance": 1.0},
            {"moment_bound": (2.0, 1.0)},
            {"moment_bound": (4.0, 3.0)},
            {"moment_bound": (1.5, 1.0)},
        ],
    )
    def test_unbounded_families_decide_both_ways(self, props):
        rng = np.random.default_rng(9)
        config = _config(expected=0.0, tol=0.2, **props)
        good = SequentialTest(config, dict(props), 1e-6, 1e-3)
        assert good.update(rng.normal(0.0, 1.0, size=50000))[0] == "pass"
        bad = SequentialTest(config, dict(props), 1e-6, 1e-3)
        assert bad.update(rng.normal(0.5, 1.0, size=50000))[0] == "fail"

    def test_expected_on_the_support_edge(self):
        """Claim "mean == 0" on [0, 1]: all-zero data passes once the upper
        BAD region is rejected; a failure needs evidence that the mean is
        beyond the tolerance, not merely one positive sample."""
        config = _config(expected=0.0, tol=0.05, bounds=(0.0, 1.0))
        zeros = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        decision, used = zeros.update(np.zeros(2000))
        assert decision == "pass"
        assert used > 10  # the upper region still needs real evidence
        positive = SequentialTest(config, self.PROPS, 1e-6, 1e-3)
        assert positive.update(np.array([0.5]))[0] is None
        decision, used = positive.update(np.full(50, 0.5))
        assert decision == "fail"
        assert used < 20

    def test_one_stray_sample_does_not_fail_a_test_at_the_edge(self):
        """ "Error rate is 0 within 1%": an early error among a few dozen
        samples puts the running mean over the tolerance, but is no evidence
        that the error rate exceeds it."""
        config = _config(expected=0.0, tol=0.01, bounds=(0.0, 1.0))
        test = SequentialTest(config, self.PROPS, 1e-8, 1e-3)
        x = np.zeros(2000)
        x[10] = 1.0
        decision, used = test.update(x)
        assert decision == "pass"
        assert used > 200  # the running mean had to come back under 1%

    def test_samples_short_of_the_bound_do_not_pass_a_test_at_the_edge(self):
        """expected + 2 tol == b: any sample below b refutes "mean >= b", but
        two of them among 32 say little about a mean of, say, 0.98 -- even
        though they bring the running mean inside the tolerance."""
        config = _config(expected=0.9, tol=0.05, bounds=(0.0, 1.0))
        test = SequentialTest(config, self.PROPS, 1e-8, 0.05)
        x = np.ones(3000)
        x[30:32] = 0.0
        decision, used = test.update(x)
        assert decision == "fail"
        assert used > 100

    @pytest.mark.parametrize("seed", range(40))
    def test_decision_is_bit_for_bit_independent_of_chunking(self, seed):
        """Decimal data with the mean on the decision threshold: rounding
        ties are frequent, so any chunk-dependent arithmetic shows up."""
        rng = np.random.default_rng(seed)
        x = rng.integers(4, 9, size=1500) / 10  # mean 0.6 == expected + tol
        config = _config(expected=0.5, tol=0.1, bounds=(0.0, 1.0))
        reference = _run(SequentialTest(config, self.PROPS, 5e-4, 5e-4), x)
        for chunk in (1, 7, 17, 256):
            test = SequentialTest(config, self.PROPS, 5e-4, 5e-4)
            assert _run(test, x, chunk=chunk) == reference
            assert test.mean == pytest.approx(float(np.mean(x[: test.n])), abs=1e-12)
