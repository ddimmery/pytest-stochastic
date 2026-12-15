"""Unit tests for parameter validation and tolerance computation."""

from __future__ import annotations

from typing import Any

import pytest

from pytest_stochastic.types import (
    InvalidPropertyError,
    InvalidToleranceError,
)
from pytest_stochastic.validation import compute_tolerance, validate_and_build_config


class TestComputeTolerance:
    def test_pure_absolute(self):
        assert compute_tolerance(0.5, 0.05, 0.0) == 0.05

    def test_pure_relative(self):
        assert compute_tolerance(100.0, 0.0, 0.02) == pytest.approx(2.0)

    def test_combined(self):
        # tol = 0.01 + 0.01 * |5.0| = 0.06
        assert compute_tolerance(5.0, 0.01, 0.01) == pytest.approx(0.06)

    def test_negative_expected(self):
        # tol = 0.0 + 0.1 * |-10.0| = 1.0
        assert compute_tolerance(-10.0, 0.0, 0.1) == pytest.approx(1.0)

    def test_both_zero_raises(self):
        with pytest.raises(InvalidToleranceError, match=r"(?i)at least one"):
            compute_tolerance(0.5, 0.0, 0.0)

    def test_negative_atol_raises(self):
        with pytest.raises(InvalidToleranceError, match="non-negative"):
            compute_tolerance(0.5, -0.1, 0.0)

    def test_negative_rtol_raises(self):
        with pytest.raises(InvalidToleranceError, match="non-negative"):
            compute_tolerance(0.5, 0.0, -0.1)

    def test_zero_expected_with_rtol_only_raises(self):
        with pytest.raises(InvalidToleranceError, match="meaningless"):
            compute_tolerance(0.0, 0.0, 0.1)

    def test_zero_expected_with_atol_ok(self):
        assert compute_tolerance(0.0, 0.05, 0.1) == 0.05


class TestValidateAndBuildConfig:
    def test_basic_valid(self):
        config = validate_and_build_config(expected=0.5, atol=0.05, bounds=(0.0, 1.0))
        assert config.expected == 0.5
        assert config.tol == 0.05
        assert config.failure_prob == 1e-8
        assert config.side == "two-sided"
        assert config.bounds == (0.0, 1.0)

    def test_declared_properties(self):
        config = validate_and_build_config(
            expected=0.5, atol=0.05, bounds=(0.0, 1.0), variance=0.1
        )
        props = config.declared_properties
        assert "bounds" in props
        assert "variance" in props
        assert "sub_gaussian_param" not in props

    def test_invalid_failure_prob(self):
        with pytest.raises(InvalidPropertyError, match="failure_prob"):
            validate_and_build_config(expected=0.5, atol=0.05, bounds=(0.0, 1.0), failure_prob=0.0)

    def test_invalid_side(self):
        with pytest.raises(InvalidPropertyError, match="side"):
            validate_and_build_config(expected=0.5, atol=0.05, bounds=(0.0, 1.0), side="invalid")

    def test_invalid_bounds_order(self):
        with pytest.raises(InvalidPropertyError, match="a < b"):
            validate_and_build_config(expected=0.5, atol=0.05, bounds=(1.0, 0.0))

    def test_negative_variance(self):
        with pytest.raises(InvalidPropertyError, match="positive"):
            validate_and_build_config(expected=0.5, atol=0.05, variance=-1.0)

    def test_no_properties_raises(self):
        with pytest.raises(InvalidPropertyError, match="At least one"):
            validate_and_build_config(expected=0.5, atol=0.05)

    def test_invalid_moment_bound_p(self):
        with pytest.raises(InvalidPropertyError, match="p must be > 1"):
            validate_and_build_config(expected=0.5, atol=0.05, moment_bound=(0.5, 1.0))

    def test_invalid_moment_bound_m(self):
        with pytest.raises(InvalidPropertyError, match="M must be positive"):
            validate_and_build_config(expected=0.5, atol=0.05, moment_bound=(1.5, -1.0))

    def test_symmetric_without_bounds_raises(self):
        with pytest.raises(InvalidPropertyError, match="symmetric"):
            validate_and_build_config(expected=0.5, atol=0.05, variance=1.0, symmetric=True)

    def test_miss_prob_defaults_to_floor(self):
        config = validate_and_build_config(expected=0.5, atol=0.05, bounds=(0.0, 1.0))
        assert config.miss_prob == 1e-3

    def test_miss_prob_never_stricter_than_failure_prob_by_default(self):
        config = validate_and_build_config(
            expected=0.5, atol=0.05, bounds=(0.0, 1.0), failure_prob=0.05
        )
        assert config.miss_prob == 0.05

    def test_explicit_miss_prob(self):
        config = validate_and_build_config(
            expected=0.5, atol=0.05, bounds=(0.0, 1.0), miss_prob=1e-9
        )
        assert config.miss_prob == 1e-9

    @pytest.mark.parametrize("miss_prob", [0.0, 1.0, -0.1])
    def test_invalid_miss_prob(self, miss_prob):
        with pytest.raises(InvalidPropertyError, match="miss_prob"):
            validate_and_build_config(
                expected=0.5, atol=0.05, bounds=(0.0, 1.0), miss_prob=miss_prob
            )

    @pytest.mark.parametrize("expected", [-0.1, 1.1])
    def test_expected_outside_bounds_raises(self, expected):
        with pytest.raises(InvalidPropertyError, match="outside the declared bounds"):
            validate_and_build_config(expected=expected, atol=0.05, bounds=(0.0, 1.0))

    @pytest.mark.parametrize("expected", [0.0, 1.0])
    def test_expected_on_bounds_is_allowed(self, expected):
        config = validate_and_build_config(expected=expected, atol=0.05, bounds=(0.0, 1.0))
        assert config.expected == expected

    @pytest.mark.parametrize(
        ("expected", "bounds", "clamped"),
        [
            (0.1 + 0.2, (0.0, 0.3), 0.3),  # 0.30000000000000004
            (3 * 0.1, (0.0, 0.3), 0.3),
            (-1e-17, (0.0, 1.0), 0.0),
            (1e9 + 1e-6, (0.0, 1e9), 1e9),
        ],
    )
    def test_expected_outside_bounds_by_rounding_noise_means_the_bound(
        self, expected, bounds, clamped
    ):
        config = validate_and_build_config(expected=expected, atol=0.05, bounds=bounds)
        assert config.expected == clamped

    @pytest.mark.parametrize(("expected", "bounds"), [(0.3 + 1e-12, (0.0, 0.3)), (-1e-12, (0, 1))])
    def test_expected_genuinely_outside_bounds_still_raises(self, expected, bounds):
        with pytest.raises(InvalidPropertyError, match="outside the declared bounds"):
            validate_and_build_config(expected=expected, atol=0.05, bounds=bounds)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"bounds": (0.0, float("inf"))},
            {"variance": float("inf")},
            {"variance": float("nan")},
            {"sub_gaussian_param": float("inf")},
            {"moment_bound": (1.5, float("inf"))},
            {"moment_bound": (float("inf"), 1.0)},
        ],
    )
    def test_non_finite_properties_raise(self, kwargs):
        with pytest.raises(InvalidPropertyError):
            validate_and_build_config(expected=0.5, atol=0.05, **kwargs)

    @pytest.mark.parametrize("kwargs", [{"expected": float("nan")}, {"atol": float("inf")}])
    def test_non_finite_tolerance_inputs_raise(self, kwargs):
        args: dict[str, Any] = {"expected": 0.5, "atol": 0.05, "bounds": (0.0, 1.0)}
        args.update(kwargs)
        with pytest.raises(InvalidToleranceError, match="finite"):
            validate_and_build_config(**args)

    def test_valid_one_sided(self):
        config = validate_and_build_config(
            expected=0.5, atol=0.05, bounds=(0.0, 1.0), side="greater"
        )
        assert config.side == "greater"
