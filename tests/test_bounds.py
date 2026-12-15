"""Unit tests for concentration inequality bounds."""

from __future__ import annotations

import math

import pytest

from pytest_stochastic.bounds import (
    BOUND_REGISTRY,
    _anderson_n,
    _bentkus_n,
    _bernoulli_kl,
    _bernstein_n,
    _binomial_upper_tail,
    _catoni_n,
    _chernoff_kl_n,
    _hoeffding_n,
    _log_inv_delta,
    _median_of_means_n,
    _sub_gaussian_n,
    _unit_tail_events,
    applicable_bounds,
    catoni_design,
    second_moment_bound,
)


class TestMedianOfMeans:
    def test_known_value(self):
        # k = ceil(8 * ln(2/0.01)) = ceil(8 * 5.298) = 43
        # block_size = ceil(4 * 1.0 / 0.1^2) = 400 (per-block Chebyshev <= 1/4)
        # n = 43 * 400 = 17200
        n = _median_of_means_n(0.1, 0.01, variance=1.0)
        k = math.ceil(8 * math.log(2 / 0.01))
        block_size = math.ceil(4 * 1.0 / 0.1**2)
        assert n == k * block_size


class TestHoeffding:
    def test_known_value(self):
        # n = ceil((b-a)^2 * ln(2/delta) / (2 * eps^2))
        # bounds=(0,1), delta=0.01, tol=0.1
        # = ceil(1 * ln(200) / 0.02) = ceil(5.298 / 0.02) = ceil(264.9) = 265
        n = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0))
        expected = math.ceil(1.0 * math.log(2 / 0.01) / (2 * 0.1**2))
        assert n == expected

    def test_wider_range_more_samples(self):
        n1 = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0))
        n2 = _hoeffding_n(0.1, 0.01, bounds=(0.0, 2.0))
        assert n2 > n1


class TestAnderson:
    def test_ties_hoeffding_when_centered(self):
        # Centered expected: reduced support 2*min(b-mu, mu-a) equals the
        # full range, so anderson coincides with two-sided Hoeffding.
        n_hoef = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0))
        n_ander = _anderson_n(0.1, 0.01, bounds=(0.0, 1.0), symmetric=True, expected=0.5)
        assert n_ander == n_hoef

    def test_improves_over_hoeffding_off_center(self):
        # Off-center expected shrinks the effective support of a symmetric
        # distribution, so fewer samples are needed than Hoeffding.
        n_hoef = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0))
        n_ander = _anderson_n(0.1, 0.01, bounds=(0.0, 1.0), symmetric=True, expected=0.2)
        assert n_ander < n_hoef

    def test_known_value(self):
        # Under the claim w(0.2) = 0.2, but the false-pass boundary at
        # expected + 2 tol = 0.4 has the wider reduced support w(0.4) = 0.4
        # (the other boundary, 0.0, sits on the edge: a point mass).
        n = _anderson_n(0.1, 0.01, bounds=(0.0, 1.0), symmetric=True, expected=0.2)
        expected_n = math.ceil(2 * 0.4**2 * math.log(2 / 0.01) / 0.1**2)
        assert n == expected_n

    def test_false_pass_boundary_is_covered(self):
        """Hoeffding with the reduced range must hold at the BAD boundary too:
        a symmetric distribution with mean expected + 2 tol can spread over
        +/- w(expected + 2 tol), which may exceed w(expected)."""
        tol, delta = 0.05, 0.01
        a, b, expected = 0.0, 1.0, 0.1
        n = _anderson_n(tol, delta, bounds=(a, b), symmetric=True, expected=expected)
        boundary = expected + 2 * tol
        w_bad = min(b - boundary, boundary - a)
        # P(mean - mu <= -tol) <= exp(-2 n tol^2 / (2 w)^2) must be <= delta / 2
        assert math.exp(-n * tol**2 / (2 * w_bad**2)) <= delta / 2

    def test_without_expected_falls_back_to_hoeffding(self):
        n = _anderson_n(0.1, 0.01, bounds=(0.0, 1.0), symmetric=True)
        assert n == _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0))

    def test_boundary_expected_raises(self):
        from pytest_stochastic.types import InvalidPropertyError

        with pytest.raises(InvalidPropertyError):
            _anderson_n(0.1, 0.01, bounds=(0.0, 1.0), symmetric=True, expected=0.0)


class TestBernstein:
    def test_known_value(self):
        # n = ceil(2*var*ln(2/d)/eps^2 + 2*(b-a)*ln(2/d)/(3*eps))
        tol, delta = 0.1, 0.01
        var, a, b = 0.05, 0.0, 1.0
        log_term = math.log(2 / delta)
        expected = math.ceil(2 * var * log_term / tol**2 + 2 * (b - a) * log_term / (3 * tol))
        n = _bernstein_n(tol, delta, bounds=(a, b), variance=var)
        assert n == expected

    def test_beats_hoeffding_with_low_variance(self):
        # With small variance, Bernstein should require fewer samples
        n_hoef = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0))
        n_bern = _bernstein_n(0.1, 0.01, bounds=(0.0, 1.0), variance=0.01)
        assert n_bern < n_hoef


class TestSubGaussian:
    def test_known_value(self):
        # n = ceil(2 * sigma^2 * ln(2/delta) / eps^2)
        sigma = 0.5
        tol, delta = 0.1, 0.01
        expected = math.ceil(2 * sigma**2 * math.log(2 / delta) / tol**2)
        n = _sub_gaussian_n(tol, delta, sub_gaussian_param=sigma)
        assert n == expected


class TestChernoffKL:
    def test_never_worse_than_hoeffding(self):
        for expected in (0.05, 0.3, 0.5, 0.9):
            for side in ("two-sided", "greater", "less"):
                n_kl = _chernoff_kl_n(0.04, 1e-6, bounds=(0.0, 1.0), expected=expected, side=side)
                n_h = _hoeffding_n(0.04, 1e-6, bounds=(0.0, 1.0), side=side)
                assert n_kl <= n_h

    def test_much_better_near_the_edge(self):
        """An accuracy-style test (mean near 1) needs several times fewer
        samples than Hoeffding, which budgets for variance 1/4."""
        n_kl = _chernoff_kl_n(0.02, 1e-8, bounds=(0.0, 1.0), expected=0.97, side="greater")
        n_h = _hoeffding_n(0.02, 1e-8, bounds=(0.0, 1.0), side="greater")
        assert n_kl < n_h / 4

    def test_known_value_one_sided(self):
        # greater: claim-true event is the lower tail at p0 (mirrored to an
        # upper tail at 1 - p0); the false-pass event is the upper tail at
        # p0 - 2t.  n is set by the smaller exponent.
        p0, t, delta = 0.9, 0.05, 1e-4
        kl_ok = _bernoulli_kl(1 - p0, t)
        kl_bad = _bernoulli_kl(p0 - 2 * t, t)
        n = _chernoff_kl_n(t, delta, bounds=(0.0, 1.0), expected=p0, side="greater")
        assert n == math.ceil(math.log(1 / delta) / min(kl_ok, kl_bad))

    def test_scale_and_shift_invariant(self):
        n_unit = _chernoff_kl_n(0.05, 1e-6, bounds=(0.0, 1.0), expected=0.2)
        n_scaled = _chernoff_kl_n(0.5, 1e-6, bounds=(-3.0, 7.0), expected=-1.0)
        assert n_unit == n_scaled

    def test_without_expected_falls_back_to_hoeffding(self):
        assert _chernoff_kl_n(0.1, 0.01, bounds=(0.0, 1.0)) == _hoeffding_n(
            0.1, 0.01, bounds=(0.0, 1.0)
        )

    def test_expected_outside_bounds_raises(self):
        from pytest_stochastic.types import InvalidPropertyError

        with pytest.raises(InvalidPropertyError, match="outside"):
            _chernoff_kl_n(0.1, 0.01, bounds=(0.0, 1.0), expected=1.5)

    @pytest.mark.parametrize("p", [0.5, 0.03, 0.99])
    @pytest.mark.parametrize("t", [1e-3, 1e-6, 1e-9, 1e-12])
    def test_relative_entropy_is_accurate_for_tiny_gaps(self, p, t):
        """KL(p + t || p) ~ t^2 / (2 p (1 - p)): the two logarithms cancel
        almost completely, which must not cost the result its digits."""
        leading = t * t / (2 * p * (1 - p))
        assert _bernoulli_kl(p, t) == pytest.approx(leading, rel=1e-9 + 10 * t / (p * (1 - p)))
        assert _bernoulli_kl(p, t) >= 2 * t * t  # Pinsker

    @pytest.mark.parametrize(("p", "t"), [(0.3, 0.2), (0.9, 0.05), (0.01, 0.5), (0.5, 0.004)])
    def test_relative_entropy_matches_the_definition(self, p, t):
        q = p + t
        definition = q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
        assert _bernoulli_kl(p, t) == pytest.approx(definition, rel=1e-12)

    def test_relative_entropy_at_the_edge(self):
        assert _bernoulli_kl(0.25, 0.75) == pytest.approx(math.log(4))

    def test_tiny_tolerance_never_beats_hoeffding_by_rounding(self):
        for tol in (1e-5, 1e-7, 1e-9):
            n_kl = _chernoff_kl_n(tol, 1e-8, bounds=(0.0, 1.0), expected=0.5)
            n_h = _hoeffding_n(tol, 1e-8, bounds=(0.0, 1.0))
            assert 0.99 * n_h <= n_kl <= n_h


class TestUnitTailEvents:
    def test_two_sided_events(self):
        events = _unit_tail_events(0.1, {"bounds": (0.0, 1.0), "expected": 0.5})
        # claim: upper at 0.5, lower at 0.5 (mirrored 0.5);
        # false pass: lower at 0.7 (mirrored 0.3), upper at 0.3.
        assert sorted(p for p, _ in events) == pytest.approx([0.3, 0.3, 0.5, 0.5])
        assert all(t == pytest.approx(0.1) for _, t in events)

    def test_infeasible_bad_region_dropped(self):
        # expected - 2 tol < a: no distribution on [0, 1] has such a mean.
        events = _unit_tail_events(0.1, {"bounds": (0.0, 1.0), "expected": 0.1, "side": "greater"})
        assert events == [(pytest.approx(0.9), pytest.approx(0.1))]

    def test_boundary_mean_on_edge_is_a_point_mass(self):
        # expected - 2 tol == a exactly (up to rounding): the BAD boundary is
        # the point mass at a, which can never produce a false pass.
        events = _unit_tail_events(
            0.15, {"bounds": (0.0, 1.0), "expected": 0.3, "side": "greater"}
        )
        assert len(events) == 1

    @pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
    def test_hypotheses_close_to_the_edge_are_kept(self, scale):
        """Only rounding noise is snapped onto the edge.  A mean a tiny but
        genuine distance inside the range is a real hypothesis: dropping
        its event would size the test as if nothing could go wrong."""
        props = {"bounds": (0.0, scale), "expected": 1e-13 * scale, "side": "less"}
        events = _unit_tail_events(1e-14 * scale, props)
        # claim true at 1e-13 (upper tail) and false pass at 1.2e-13 (mirrored).
        assert [p for p, _ in events] == pytest.approx([1e-13, 1 - 1.2e-13], rel=1e-9)
        assert _chernoff_kl_n(1e-14 * scale, 1e-8, **props) > 10**12

    def test_large_offset_does_not_swallow_the_hypothesis(self):
        props = {"bounds": (2e9, 2e9 + 10.0), "expected": 2e9 + 0.001, "side": "less"}
        events = _unit_tail_events(1.0, props)
        assert events[0][0] == pytest.approx(1e-4, rel=1e-3)


class TestBentkus:
    def test_improves_over_hoeffding_one_sided(self):
        n_hoef = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0), side="greater")
        n_bent = _bentkus_n(0.1, 0.01, bounds=(0.0, 1.0), side="greater", expected=0.5)
        assert n_bent <= n_hoef

    def test_returns_positive(self):
        n = _bentkus_n(0.1, 0.01, bounds=(0.0, 1.0), expected=0.5)
        assert n >= 1

    def test_without_expected_falls_back_to_hoeffding(self):
        assert _bentkus_n(0.1, 0.01, bounds=(0.0, 1.0)) == _hoeffding_n(
            0.1, 0.01, bounds=(0.0, 1.0)
        )

    @pytest.mark.parametrize("expected", [0.5, 0.9, 0.03])
    @pytest.mark.parametrize("side", ["two-sided", "greater", "less"])
    @pytest.mark.parametrize("delta", [1e-2, 1e-4, 1e-8])
    def test_bound_holds_at_returned_n(self, expected, side, delta):
        """The Bentkus condition must hold, at the returned n, for every tail
        event the fixed-n rule has to control."""
        tol = 0.02
        props = {"bounds": (0.0, 1.0), "expected": expected, "side": side}
        n = _bentkus_n(tol, delta, **props)
        budget = delta / (2 if side == "two-sided" else 1)
        c_bentkus = math.e**2 / 2
        for p, t in _unit_tail_events(tol, props):
            tail = _binomial_upper_tail(math.floor(n * (p + t) - 1e-9), n, p)
            assert c_bentkus * tail <= budget

    @pytest.mark.parametrize("tol", [1e-4, 3e-5, 1e-5, 1e-6, 1e-9])
    @pytest.mark.parametrize("expected", [0.5, 0.01])
    def test_tiny_tolerance_does_not_crash(self, tol, expected):
        """The binomial tail cannot be evaluated beyond n ~ 2^31; there the
        (always valid) relative-entropy bound takes over."""
        props = {"bounds": (0.0, 1.0), "expected": expected}
        n = _bentkus_n(tol, 1e-8, **props)
        n_kl = _chernoff_kl_n(tol, 1e-8, **props)
        assert 0.5 * n_kl < n <= 1.01 * n_kl
        if n_kl > 2**30:
            assert n == n_kl

    def test_binomial_tail_matches_scipy(self):
        from scipy import stats as sp_stats

        for k, n, p in [
            (0, 10, 0.3),
            (3, 10, 0.3),
            (10, 10, 0.3),
            (11, 10, 0.3),
            (700, 1000, 0.6),
        ]:
            assert _binomial_upper_tail(k, n, p) == pytest.approx(
                float(sp_stats.binom.sf(k - 1, n, p)), rel=1e-10, abs=1e-300
            )


class TestBoundRegistry:
    def test_registry_not_empty(self):
        assert len(BOUND_REGISTRY) > 0

    def test_all_names_unique(self):
        names = [b.name for b in BOUND_REGISTRY]
        assert len(names) == len(set(names))

    def test_applicable_with_bounds(self):
        result = applicable_bounds({"bounds": (0.0, 1.0)}, "two-sided")
        names = {b.name for b in result}
        assert names == {"hoeffding", "chernoff_kl", "bentkus"}

    def test_applicable_with_variance(self):
        result = applicable_bounds({"variance": 1.0}, "two-sided")
        names = {b.name for b in result}
        assert names == {"median_of_means", "catoni"}

    def test_catoni_applicable_with_any_moment_information(self):
        for props in ({"variance": 1.0}, {"moment_bound": (1.5, 1.0)}, {"variance_tuned": 0.2}):
            names = {b.name for b in applicable_bounds(props, "two-sided")}
            assert "catoni" in names
        assert "catoni" not in {b.name for b in applicable_bounds({"bounds": (0, 1)}, "less")}

    def test_applicable_with_bounds_and_variance(self):
        result = applicable_bounds({"bounds": (0.0, 1.0), "variance": 0.1}, "two-sided")
        names = {b.name for b in result}
        assert "bernstein" in names
        assert "hoeffding" in names

    def test_anderson_requires_symmetric(self):
        result = applicable_bounds({"bounds": (0.0, 1.0)}, "two-sided")
        names = {b.name for b in result}
        assert "anderson" not in names

        result = applicable_bounds({"bounds": (0.0, 1.0), "symmetric": True}, "two-sided")
        names = {b.name for b in result}
        assert "anderson" in names

    def test_anderson_two_sided_only(self):
        result = applicable_bounds({"bounds": (0.0, 1.0), "symmetric": True}, "greater")
        names = {b.name for b in result}
        assert "anderson" not in names

    def test_bentkus_supports_every_side(self):
        for side in ("two-sided", "greater", "less"):
            names = {b.name for b in applicable_bounds({"bounds": (0.0, 1.0)}, side)}
            assert "bentkus" in names

    def test_no_properties_no_bounds(self):
        result = applicable_bounds({}, "two-sided")
        assert result == []

    def test_tighter_bounds_yield_smaller_n(self):
        """Bounds with more information should require fewer samples."""
        props_bounds_only = {"bounds": (0.0, 1.0)}
        props_bounds_var = {"bounds": (0.0, 1.0), "variance": 0.05}

        # Get best n for each property set
        tol, delta = 0.05, 1e-6
        ns_bounds = [
            b.compute_n(tol, delta, **props_bounds_only)
            for b in applicable_bounds(props_bounds_only, "two-sided")
        ]
        ns_bounds_var = [
            b.compute_n(tol, delta, **props_bounds_var)
            for b in applicable_bounds(props_bounds_var, "two-sided")
        ]
        assert min(ns_bounds_var) < min(ns_bounds)


class TestCatoni:
    def test_returns_positive(self):
        n = _catoni_n(0.1, 0.01, moment_bound=(1.5, 1.0))
        assert n >= 1

    def test_variance_is_a_second_moment_bound(self):
        """variance=v must give the same design as moment_bound=(2, v)."""
        assert _catoni_n(0.1, 0.01, variance=0.7) == _catoni_n(0.1, 0.01, moment_bound=(2.0, 0.7))

    def test_always_beats_median_of_means(self):
        for variance, tol in [(1.0, 0.1), (1e-4, 0.1), (25.0, 0.01)]:
            for side in ("two-sided", "greater"):
                n_cat = _catoni_n(tol, 1e-6, variance=variance, side=side)
                n_mom = _median_of_means_n(tol, 1e-6, variance=variance, side=side)
                assert n_cat < n_mom

    def test_high_order_moment_implies_variance_bound(self):
        """For p > 2 the von Bahr-Esseen block argument does not apply; the
        bound must go through Lyapunov: Var <= M^(2/p)."""
        p, m = 4.0, 3.0  # e.g. a standard normal has E|X|^4 = 3
        assert second_moment_bound({"moment_bound": (p, m)}) == pytest.approx(m ** (2 / p))
        tol, delta = 0.1, 0.01
        n = _catoni_n(tol, delta, moment_bound=(p, m))
        assert n == math.ceil(2 * math.log(2 / delta) * (m ** (2 / p) / tol**2 + 1))

    def test_design_prefers_cheaper_construction(self):
        log_term = math.log(2 / 0.01)
        # A loose variance next to a tight low-order moment: the block
        # construction is cheaper and must be the one reported.
        n, p, m = catoni_design(1.0, log_term, {"variance": 100.0, "moment_bound": (1.5, 0.01)})
        assert (p, m) == (1.5, 0.01)
        assert n == math.ceil(8 * log_term) * 1
        # A tight variance wins over a loose low-order moment.
        n, p, m = catoni_design(0.1, log_term, {"variance": 1.0, "moment_bound": (1.5, 5.0)})
        assert (p, m) == (2.0, 1.0)

    def test_tightest_second_moment_source_is_used(self):
        props = {"variance": 2.0, "variance_tuned": 0.5, "moment_bound": (2.0, 1.0)}
        assert second_moment_bound(props) == 0.5

    def test_higher_p_fewer_samples(self):
        n1 = _catoni_n(0.1, 0.01, moment_bound=(1.2, 1.0))
        n2 = _catoni_n(0.1, 0.01, moment_bound=(1.8, 1.0))
        # Higher p (closer to 2) should generally give fewer samples
        # when the moment constant M is the same
        assert n2 <= n1

    def test_known_value_p2(self):
        """p = 2 uses Catoni's rate: n = ceil(2 ln(2/delta) (M/eps^2 + 1))."""
        tol, delta, m = 0.05, 0.01, 1.0
        n = _catoni_n(tol, delta, moment_bound=(2.0, m))
        assert n == math.ceil(2 * math.log(2 / delta) * (m / tol**2 + 1))

    def test_known_value_p_less_than_2(self):
        """1 < p < 2 uses median-of-means blocks sized via von Bahr-Esseen."""
        tol, delta, p, m = 0.5, 0.01, 1.5, 1.0
        n = _catoni_n(tol, delta, moment_bound=(p, m))
        block = math.ceil((8 * m / tol**p) ** (1 / (p - 1)))
        k = math.ceil(8 * math.log(2 / delta))
        assert n == k * block

    def test_p2_scales_inverse_square_in_tolerance(self):
        """Halving the tolerance must roughly quadruple n (the old formula
        scaled as eps^(-4/3), which was unsound)."""
        n1 = _catoni_n(0.1, 0.01, moment_bound=(2.0, 1.0))
        n2 = _catoni_n(0.05, 0.01, moment_bound=(2.0, 1.0))
        assert n2 >= 3.9 * n1


class TestEdgeCases:
    """Test edge cases across bounds."""

    @pytest.mark.parametrize(
        "bound_fn,props",
        [
            (_hoeffding_n, {"bounds": (0.0, 1.0)}),
            (_bernstein_n, {"bounds": (0.0, 1.0), "variance": 0.1}),
            (_sub_gaussian_n, {"sub_gaussian_param": 0.5}),
        ],
    )
    def test_all_return_positive(self, bound_fn, props):
        n = bound_fn(0.1, 0.01, **props)
        assert n >= 1

    @pytest.mark.parametrize(
        "bound_fn,props",
        [
            (_hoeffding_n, {"bounds": (0.0, 1.0)}),
            (_bernstein_n, {"bounds": (0.0, 1.0), "variance": 0.1}),
            (_sub_gaussian_n, {"sub_gaussian_param": 0.5}),
        ],
    )
    def test_smaller_tolerance_more_samples(self, bound_fn, props):
        n1 = bound_fn(0.1, 0.01, **props)
        n2 = bound_fn(0.01, 0.01, **props)
        assert n2 > n1

    @pytest.mark.parametrize(
        "bound_fn,props",
        [
            (_hoeffding_n, {"bounds": (0.0, 1.0)}),
            (_bernstein_n, {"bounds": (0.0, 1.0), "variance": 0.1}),
            (_sub_gaussian_n, {"sub_gaussian_param": 0.5}),
        ],
    )
    def test_smaller_delta_more_samples(self, bound_fn, props):
        n1 = bound_fn(0.1, 0.1, **props)
        n2 = bound_fn(0.1, 0.001, **props)
        assert n2 > n1


class TestLogInvDelta:
    """Tests for the _log_inv_delta helper."""

    def test_two_sided_uses_factor_2(self):
        assert _log_inv_delta(0.01, "two-sided") == math.log(2 / 0.01)

    def test_one_sided_uses_factor_1(self):
        assert _log_inv_delta(0.01, "greater") == math.log(1 / 0.01)
        assert _log_inv_delta(0.01, "less") == math.log(1 / 0.01)

    def test_one_sided_less_than_two_sided(self):
        assert _log_inv_delta(0.01, "greater") < _log_inv_delta(0.01, "two-sided")


class TestOneSidedOptimization:
    """One-sided tests should require fewer samples than two-sided."""

    @pytest.mark.parametrize(
        "bound_fn,props",
        [
            (_hoeffding_n, {"bounds": (0.0, 1.0)}),
            (_bernstein_n, {"bounds": (0.0, 1.0), "variance": 0.1}),
            (_sub_gaussian_n, {"sub_gaussian_param": 0.5}),
            (_median_of_means_n, {"variance": 1.0}),
        ],
    )
    def test_one_sided_fewer_samples(self, bound_fn, props):
        n_two = bound_fn(0.1, 0.01, side="two-sided", **props)
        n_greater = bound_fn(0.1, 0.01, side="greater", **props)
        n_less = bound_fn(0.1, 0.01, side="less", **props)
        assert n_greater < n_two
        assert n_less < n_two
        assert n_greater == n_less

    def test_hoeffding_one_sided_uses_log_1_over_delta(self):
        """Hoeffding one-sided: n = ceil((b-a)^2 * ln(1/delta) / (2 * eps^2))."""
        n = _hoeffding_n(0.1, 0.01, bounds=(0.0, 1.0), side="greater")
        expected = math.ceil(1.0 * math.log(1 / 0.01) / (2 * 0.1**2))
        assert n == expected


class TestMissProbBudget:
    """An explicit false-pass budget only ever tightens the per-tail budget."""

    def test_loose_miss_prob_changes_nothing(self):
        assert _log_inv_delta(1e-6, "two-sided", 1e-3) == _log_inv_delta(1e-6, "two-sided")
        assert _hoeffding_n(0.1, 1e-6, bounds=(0.0, 1.0), miss_prob=1e-3) == _hoeffding_n(
            0.1, 1e-6, bounds=(0.0, 1.0)
        )

    def test_strict_miss_prob_binds(self):
        # The false pass goes through a single tail, so miss_prob is not halved.
        assert _log_inv_delta(1e-2, "two-sided", 1e-6) == math.log(1 / 1e-6)
        assert _hoeffding_n(0.1, 1e-2, bounds=(0.0, 1.0), miss_prob=1e-6) > _hoeffding_n(
            0.1, 1e-2, bounds=(0.0, 1.0)
        )

    @pytest.mark.parametrize(
        "bound_fn,props",
        [
            (_hoeffding_n, {"bounds": (0.0, 1.0)}),
            (_chernoff_kl_n, {"bounds": (0.0, 1.0), "expected": 0.3}),
            (_bentkus_n, {"bounds": (0.0, 1.0), "expected": 0.3}),
            (_bernstein_n, {"bounds": (0.0, 1.0), "variance": 0.1}),
            (_sub_gaussian_n, {"sub_gaussian_param": 0.5}),
            (_median_of_means_n, {"variance": 1.0}),
            (_catoni_n, {"variance": 1.0}),
            (_catoni_n, {"moment_bound": (1.5, 1.0)}),
            (_anderson_n, {"bounds": (0.0, 1.0), "symmetric": True, "expected": 0.3}),
        ],
    )
    def test_every_bound_honours_miss_prob(self, bound_fn, props):
        loose = bound_fn(0.1, 1e-2, **props)
        strict = bound_fn(0.1, 1e-2, miss_prob=1e-8, **props)
        assert strict > loose
