"""Calibration tests: bounds must respect their failure budgets.

These tests simulate the actual estimator path at the sample sizes the
framework computes and check the observed false-failure rate against the
declared budget.  They are seeded, so they are deterministic; the budgets
use a moderate delta so a handful of trials has real detection power.

They exist because the unit tests merely codify the formulas — only a
simulation can catch a formula that is self-consistent but statistically
unsound (as the pre-fix Catoni bound was: 16.5% observed failures against a
1% budget).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy import stats as sp_stats

from pytest_stochastic.bounds import _bentkus_n, _catoni_n, _median_of_means_n
from pytest_stochastic.runtime import compute_estimate
from pytest_stochastic.types import EstimatorType, TestConfig


def _failure_rate(sampler, n: int, estimator, trials: int, tol: float) -> float:
    failures = sum(abs(estimator(sampler(n))) >= tol for _ in range(trials))
    return failures / trials


class TestCatoniCalibration:
    def test_p2_heavy_tail_within_budget(self):
        """Catoni (p=2) on scaled Student-t(3): mean 0, variance 1 = M."""
        tol, delta, m = 0.1, 0.01, 1.0
        n = _catoni_n(tol, delta, moment_bound=(2.0, m))
        config = TestConfig(
            expected=0.0,
            tol=tol,
            failure_prob=delta,
            side="two-sided",
            moment_bound=(2.0, m),
        )
        rng = np.random.default_rng(1234)
        trials = 400

        def sampler(k: int) -> np.ndarray:
            return rng.standard_t(df=3, size=k) / math.sqrt(3)

        rate = _failure_rate(
            sampler,
            n,
            lambda s: compute_estimate(s, EstimatorType.CATONI_M_ESTIMATOR, config),
            trials,
            tol,
        )
        # 3-sigma slack above the budget for the finite number of trials.
        assert rate <= delta + 3 * math.sqrt(delta / trials)

    def test_p15_infinite_variance_within_budget(self):
        """Catoni (p=1.5) on a symmetric Pareto mixture with infinite
        variance but finite 1.5th central moment."""
        p, tail = 1.5, 1.9  # tail < 2 => infinite variance; E|X|^1.5 finite
        m = tail / (tail - p)  # E|X|^p for symmetric Pareto(alpha=tail), |X| >= 1
        tol, delta = 1.0, 0.01
        n = _catoni_n(tol, delta, moment_bound=(p, m))
        config = TestConfig(
            expected=0.0,
            tol=tol,
            failure_prob=delta,
            side="two-sided",
            moment_bound=(p, m),
        )
        rng = np.random.default_rng(99)
        trials = 100

        def sampler(k: int) -> np.ndarray:
            magnitude = rng.pareto(tail, size=k) + 1.0
            sign = rng.choice([-1.0, 1.0], size=k)
            return magnitude * sign  # symmetric about 0 => mean 0

        rate = _failure_rate(
            sampler,
            n,
            lambda s: compute_estimate(s, EstimatorType.CATONI_M_ESTIMATOR, config),
            trials,
            tol,
        )
        assert rate <= delta + 3 * math.sqrt(delta / trials)


class TestMedianOfMeansCalibration:
    def test_heavy_tail_within_budget(self):
        tol, delta, var = 0.2, 0.01, 1.0
        n = _median_of_means_n(tol, delta, variance=var)
        config = TestConfig(
            expected=0.0, tol=tol, failure_prob=delta, side="two-sided", variance=var
        )
        rng = np.random.default_rng(7)
        trials = 200

        def sampler(k: int) -> np.ndarray:
            return rng.standard_t(df=3, size=k) / math.sqrt(3)  # variance 1

        rate = _failure_rate(
            sampler,
            n,
            lambda s: compute_estimate(s, EstimatorType.MEDIAN_OF_MEANS, config),
            trials,
            tol,
        )
        assert rate <= delta + 3 * math.sqrt(delta / trials)


class TestBentkusCalibration:
    def test_exact_worst_case_within_budget(self):
        """No simulation needed: the worst case on [0, 1] with the mean at
        the midpoint is Bernoulli(1/2), whose tail is exactly binomial."""
        for delta in (1e-2, 1e-4, 1e-6, 1e-8):
            tol = 0.1
            n = _bentkus_n(tol, delta, bounds=(0.0, 1.0), side="less")
            # Test fails iff sample mean >= 0.5 + tol.
            k_star = math.ceil(n * (0.5 + tol))
            exact_failure = float(sp_stats.binom.sf(k_star - 1, n, 0.5))
            assert exact_failure <= delta


class TestMeanAwareBoundsExact:
    """Chernoff-KL and Bentkus size the test from where the mean sits in the
    range.  Bernoulli laws are the extremal case for both, and their tails
    are exactly binomial, so both guarantees can be checked without noise."""

    @staticmethod
    def _false_fail(n: int, p: float, tol: float, side: str) -> float:
        """P(test fails) for Bernoulli(p) samples when the claim is exactly true."""
        dist = sp_stats.binom(n, p)
        # Fail iff mean >= p + tol (upper) or mean <= p - tol (lower).
        upper = float(dist.sf(math.ceil(n * (p + tol) - 1e-9) - 1))
        lower = float(dist.cdf(math.floor(n * (p - tol) + 1e-9)))
        return {"two-sided": upper + lower, "less": upper, "greater": lower}[side]

    @staticmethod
    def _false_pass(n: int, expected: float, tol: float, side: str) -> float:
        """Largest P(test passes) over Bernoulli means on a BAD boundary."""
        worst = 0.0
        if side in ("two-sided", "less") and expected + 2 * tol <= 1.0:
            # Pass needs mean < expected + tol while the truth is expected + 2 tol.
            dist = sp_stats.binom(n, expected + 2 * tol)
            worst = max(worst, float(dist.cdf(math.ceil(n * (expected + tol) + 1e-9) - 1)))
        if side in ("two-sided", "greater") and expected - 2 * tol >= 0.0:
            dist = sp_stats.binom(n, expected - 2 * tol)
            worst = max(worst, float(dist.sf(math.floor(n * (expected - tol) - 1e-9))))
        return worst

    def test_both_guarantees_hold_exactly(self):
        from pytest_stochastic.bounds import _chernoff_kl_n

        cases = 0
        for sizer in (_chernoff_kl_n, _bentkus_n):
            for expected in (0.0, 0.02, 0.1, 0.5, 0.9, 0.98, 1.0):
                for tol in (0.01, 0.05, 0.2):
                    for side in ("two-sided", "greater", "less"):
                        for delta, miss in ((1e-2, 1e-2), (1e-6, 1e-3), (1e-8, 1e-8)):
                            n = sizer(
                                tol,
                                delta,
                                bounds=(0.0, 1.0),
                                side=side,
                                expected=expected,
                                miss_prob=miss,
                            )
                            assert self._false_fail(n, expected, tol, side) <= delta
                            assert self._false_pass(n, expected, tol, side) <= miss
                            cases += 1
        assert cases == 2 * 7 * 3 * 3 * 3

    def test_guarantees_hold_on_a_shifted_and_scaled_range(self):
        """The reduction to the unit interval must carry the mean with it."""
        from pytest_stochastic.bounds import _chernoff_kl_n

        a, b, expected, tol = -3.0, 5.0, 4.2, 0.4  # unit mean 0.9, unit tol 0.05
        for sizer in (_chernoff_kl_n, _bentkus_n):
            n = sizer(tol, 1e-6, bounds=(a, b), side="two-sided", expected=expected)
            unit = sizer(0.05, 1e-6, bounds=(0.0, 1.0), side="two-sided", expected=0.9)
            assert n == unit
            assert self._false_fail(n, 0.9, 0.05, "two-sided") <= 1e-6


# ---------------------------------------------------------------------------
# Sequential testing: end-to-end error rates
# ---------------------------------------------------------------------------


def _error_rates(config: TestConfig, ok_sampler, bad_sampler, trials: int, seed: int):
    """Run the full test (sequential stage plus fixed-n fallback) *trials*
    times under OK and under BAD; return (false-fail rate, false-pass rate,
    mean samples under OK, n_max)."""
    from pytest_stochastic.runtime import run_test
    from pytest_stochastic.selection import build_plan

    plan = build_plan(config)
    false_fail = false_pass = used = 0
    for trial in range(trials):
        ok = run_test(ok_sampler, plan, seed=seed + trial)
        false_fail += not ok.passed
        used += ok.n
        bad = run_test(bad_sampler, plan, seed=seed + trials + trial)
        false_pass += bad.passed
    return false_fail / trials, false_pass / trials, used / trials, plan.n_max


class TestSequentialCalibration:
    """Both error guarantees must survive optional stopping.

    Budgets are set to 5% so that a broken stopping rule (which typically
    inflates the error several-fold -- naive repeated testing at this many
    looks would exceed 30%) is detected with a few hundred seeded trials.
    Each BAD sampler sits exactly on the boundary of the BAD region, where
    a false pass is most likely.
    """

    ALPHA = BETA = 0.05
    TRIALS = 300

    def _check(self, config, ok_sampler, bad_sampler, seed):
        false_fail, false_pass, mean_n, n_max = _error_rates(
            config, ok_sampler, bad_sampler, self.TRIALS, seed
        )
        slack = 3 * math.sqrt(0.05 * 0.95 / self.TRIALS)
        assert false_fail <= self.ALPHA + slack
        assert false_pass <= self.BETA + slack
        # ... and early stopping must actually pay for itself.
        assert mean_n < n_max
        return false_fail, false_pass, mean_n, n_max

    def _config(self, **kwargs) -> TestConfig:
        base: dict[str, Any] = {
            "failure_prob": self.ALPHA,
            "miss_prob": self.BETA,
            "side": "two-sided",
        }
        base.update(kwargs)
        return TestConfig(**base)

    def test_bounded_bernoulli_two_sided(self):
        """Bernoulli(1/2) has the largest variance the bounds allow."""
        config = self._config(expected=0.5, tol=0.1, bounds=(0.0, 1.0))
        self._check(
            config,
            lambda rng: float(rng.random() < 0.5),
            lambda rng: float(rng.random() < 0.7),
            seed=1000,
        )

    def test_bounded_low_variance_two_sided(self):
        config = self._config(expected=0.5, tol=0.02, bounds=(0.0, 1.0))
        _, _, mean_n, n_max = self._check(
            config,
            lambda rng: 0.5 + 0.05 * (rng.random() - 0.5),
            lambda rng: 0.54 + 0.05 * (rng.random() - 0.5),
            seed=2000,
        )
        assert mean_n < n_max / 10

    def test_bounded_accuracy_one_sided(self):
        """The model-accuracy case: 'accuracy >= 0.9' judged on Bernoulli data."""
        config = self._config(expected=0.9, tol=0.05, side="greater", bounds=(0.0, 1.0))
        self._check(
            config,
            lambda rng: float(rng.random() < 0.9),
            lambda rng: float(rng.random() < 0.8),
            seed=3000,
        )

    def test_bounded_one_sided_less_near_the_edge(self):
        config = self._config(expected=0.05, tol=0.04, side="less", bounds=(0.0, 1.0))
        self._check(
            config,
            lambda rng: float(rng.random() < 0.05),
            lambda rng: float(rng.random() < 0.13),
            seed=4000,
        )

    def test_sub_gaussian(self):
        config = self._config(expected=0.0, tol=0.5, sub_gaussian_param=1.0)
        self._check(
            config,
            lambda rng: rng.standard_normal(),
            lambda rng: 1.0 + rng.standard_normal(),
            seed=5000,
        )

    def test_sub_gaussian_rademacher(self):
        """Rademacher attains the sub-Gaussian MGF bound most closely."""
        config = self._config(expected=0.0, tol=0.5, sub_gaussian_param=1.0)
        self._check(
            config,
            lambda rng: float(rng.choice([-1.0, 1.0])),
            lambda rng: 1.0 + float(rng.choice([-1.0, 1.0])),
            seed=6000,
        )

    def test_variance_only_heavy_tail(self):
        """Student-t(3) scaled to unit variance: no MGF, only two moments."""
        config = self._config(expected=0.0, tol=0.5, variance=1.0)

        def t3(rng):
            return rng.standard_t(df=3) / math.sqrt(3)

        self._check(config, t3, lambda rng: 1.0 + t3(rng), seed=7000)

    def test_variance_only_skewed(self):
        """Centred exponential: skewed, unbounded on one side."""
        config = self._config(expected=1.0, tol=0.5, variance=1.0)
        self._check(
            config,
            lambda rng: rng.exponential(1.0),
            lambda rng: rng.exponential(1.0) - 1.0,
            seed=8000,
        )

    def test_infinite_variance_moment_bound(self):
        """Symmetric Pareto(1.9): infinite variance, E|X|^1.5 = 4.75."""
        tail, p = 1.9, 1.5
        config = self._config(expected=0.0, tol=2.0, moment_bound=(p, tail / (tail - p)))

        def pareto(rng):
            return (rng.pareto(tail) + 1.0) * rng.choice([-1.0, 1.0])

        self._check(config, pareto, lambda rng: 4.0 + pareto(rng), seed=9000)

    def test_bounds_plus_variance(self):
        config = self._config(expected=0.5, tol=0.05, bounds=(0.0, 1.0), variance=0.01)
        self._check(
            config,
            lambda rng: float(np.clip(rng.normal(0.5, 0.1), 0, 1)),
            lambda rng: float(np.clip(rng.normal(0.6, 0.1), 0, 1)),
            seed=10000,
        )

    @staticmethod
    def _sequential_rate(config, mean, verdict, alpha, beta, trials=300, horizon=1000):
        """How often the sequential stage alone returns *verdict* when the
        samples are two-point on the declared bounds with the given mean
        (the most adversarial law for a bounded statistic)."""
        from pytest_stochastic.sequential import SequentialTest

        a, b = config.bounds
        rng = np.random.default_rng([trials, horizon, int(1e6 * (mean - a) / (b - a))])
        hits = 0
        for _ in range(trials):
            x = np.where(rng.random(horizon) < (mean - a) / (b - a), b, a).astype(float)
            test = SequentialTest(config, dict(config.declared_properties), alpha, beta)
            hits += test.update(x)[0] == verdict
        return hits / trials

    def test_expected_on_the_edge_of_the_support(self):
        """ "The error rate is 0, within 2%": "mean == 0" on [0, 1] is
        disproved by the first error, but a failure must rest on evidence
        that the rate is beyond the tolerance.  The false-failure guarantee
        therefore extends to every rate up to half the tolerance."""
        from pytest_stochastic.sequential import ok_nulls

        slack = 3 * math.sqrt(0.05 * 0.95 / 300)
        for side in ("two-sided", "less"):
            config = self._config(expected=0.0, tol=0.02, bounds=(0.0, 1.0), side=side)
            boundary = ok_nulls(config)[-1][0]
            assert boundary == pytest.approx(0.01)
            for rate in (0.002, boundary):
                rate_failed = self._sequential_rate(config, rate, "fail", self.ALPHA, self.BETA)
                assert rate_failed <= self.ALPHA + slack

    def test_bad_region_touching_the_edge_of_the_support(self):
        """expected + 2 tol == 1 on [0, 1]: "mean >= 1" is disproved by the
        first sample below 1, but a pass must rest on evidence that the mean
        is not far above the tolerance.  The false-pass guarantee therefore
        extends down to the midpoint between the threshold and the bound."""
        from pytest_stochastic.sequential import bad_regions

        slack = 3 * math.sqrt(0.05 * 0.95 / 300)
        for side in ("two-sided", "less"):
            config = self._config(expected=0.9, tol=0.05, bounds=(0.0, 1.0), side=side)
            boundary = bad_regions(config)[-1][0]
            assert boundary == pytest.approx(0.975)
            for mean in (boundary, 0.99):
                rate_passed = self._sequential_rate(config, mean, "pass", self.ALPHA, self.BETA)
                assert rate_passed <= self.BETA + slack

    def test_guarantees_do_not_depend_on_the_scale_or_offset_of_the_data(self):
        """The same test expressed in other units -- a tiny range, a huge
        offset -- must keep its guarantees.  Hypotheses a small but genuine
        distance inside the range must not be mistaken for hypotheses *on*
        its edge (which a single sample refutes): a tolerance for that
        confusion that is not relative to the range breaks exactly here."""
        from pytest_stochastic.sequential import bad_regions

        slack = 3 * math.sqrt(0.05 * 0.95 / 300)
        for scale, offset in ((1.0, 0.0), (1e-11, 0.0), (0.01, 2e9)):
            a, b = offset, offset + scale
            # Claim true, with the expected value 5% into the range.
            near_ok = self._config(
                expected=offset + 0.05 * scale, tol=0.1 * scale, bounds=(a, b), side="less"
            )
            rate_failed = self._sequential_rate(
                near_ok, near_ok.expected, "fail", self.ALPHA, self.BETA
            )
            assert rate_failed <= self.ALPHA + slack
            # Claim false, with the mean on the boundary of the BAD region.
            near_bad = self._config(
                expected=offset + 0.5 * scale, tol=0.245 * scale, bounds=(a, b)
            )
            boundary = bad_regions(near_bad)[0][0]
            assert boundary == pytest.approx(offset + 0.1275 * scale, rel=1e-12)
            rate_passed = self._sequential_rate(near_bad, boundary, "pass", self.ALPHA, self.BETA)
            assert rate_passed <= self.BETA + slack

    def test_indifference_zone_follows_the_tolerance_rule(self):
        """Between OK and BAD neither guarantee applies, but the verdict
        must still be the tolerance rule's: clearly inside tol passes,
        clearly outside fails."""
        from pytest_stochastic.runtime import run_test
        from pytest_stochastic.selection import build_plan

        config = self._config(expected=0.5, tol=0.05, bounds=(0.0, 1.0))
        plan = build_plan(config)
        inside = [
            run_test(lambda rng: 0.53 + 0.02 * (rng.random() - 0.5), plan, seed=s).passed
            for s in range(50)
        ]
        outside = [
            run_test(lambda rng: 0.57 + 0.02 * (rng.random() - 0.5), plan, seed=s).passed
            for s in range(50)
        ]
        assert all(inside)
        assert not any(outside)

    def test_fallback_decides_when_evidence_never_accumulates(self):
        """A mean sitting on the pass/fail threshold never certifies either
        verdict; the test must stop at n_max with the fixed-n rule."""
        from pytest_stochastic.runtime import run_test
        from pytest_stochastic.selection import build_plan

        config = self._config(expected=0.5, tol=0.1, bounds=(0.0, 1.0))
        plan = build_plan(config)
        results = [
            run_test(lambda rng: float(rng.random() < 0.6), plan, seed=s) for s in range(40)
        ]
        at_cap = [r for r in results if not r.stopped_early]
        assert at_cap, "expected some runs to reach the cap"
        assert all(r.n == plan.n_max for r in at_cap)
        assert all(r.n <= plan.n_max for r in results)


class TestSequentialEfficiency:
    """Regression guard for the headline efficiency claim: at the default
    budgets, typical passing tests need a small fraction of the classical
    fixed sample size (Hoeffding at the same failure_prob)."""

    @staticmethod
    def _mean_n(config: TestConfig, sampler, trials: int = 20) -> tuple[float, int]:
        from pytest_stochastic.runtime import run_test
        from pytest_stochastic.selection import build_plan

        plan = build_plan(config)
        results = [run_test(sampler, plan, seed=s) for s in range(trials)]
        assert all(r.passed for r in results)
        return sum(r.n for r in results) / trials, plan.n_max

    def test_bounded_uniform(self):
        config = TestConfig(
            expected=0.5,
            tol=0.05,
            failure_prob=1e-8,
            miss_prob=1e-3,
            side="two-sided",
            bounds=(0.0, 1.0),
        )
        hoeffding = math.ceil(math.log(2 / 1e-8) / (2 * 0.05**2))  # 3823
        mean_n, n_max = self._mean_n(config, lambda rng: rng.random())
        assert mean_n < hoeffding / 10
        assert n_max <= 1.05 * hoeffding

    def test_accuracy_threshold(self):
        """'Accuracy >= 0.9' with a model that is 96% accurate."""
        config = TestConfig(
            expected=0.9,
            tol=0.03,
            failure_prob=1e-8,
            miss_prob=1e-3,
            side="greater",
            bounds=(0.0, 1.0),
        )
        hoeffding = math.ceil(math.log(1 / 1e-8) / (2 * 0.03**2))
        mean_n, _ = self._mean_n(config, lambda rng: float(rng.random() < 0.96))
        assert mean_n < hoeffding / 10

    def test_same_guarantees_still_much_cheaper(self):
        """Even with miss_prob as strict as failure_prob, low-variance data
        stops an order of magnitude early."""
        config = TestConfig(
            expected=0.5,
            tol=0.05,
            failure_prob=1e-8,
            miss_prob=1e-8,
            side="two-sided",
            bounds=(0.0, 1.0),
        )
        hoeffding = math.ceil(math.log(2 / 1e-8) / (2 * 0.05**2))
        mean_n, _ = self._mean_n(config, lambda rng: 0.5 + 0.1 * (rng.random() - 0.5))
        assert mean_n < hoeffding / 10

    def test_variance_only(self):
        config = TestConfig(
            expected=0.0,
            tol=0.1,
            failure_prob=1e-8,
            miss_prob=1e-3,
            side="two-sided",
            variance=1.0,
        )
        mom = 8 * math.log(2 / 1e-8) * 4 / 0.1**2  # median-of-means, the old default
        mean_n, n_max = self._mean_n(config, lambda rng: rng.standard_normal(), trials=10)
        assert n_max < mom / 10
        assert mean_n < n_max / 2
