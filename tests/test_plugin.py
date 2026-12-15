"""Integration tests for pytest plugin hooks."""

from __future__ import annotations

import pytest


def test_stochastic_marker_applied(pytester: pytest.Pytester):
    """Verify that @stochastic_test decorated functions get the 'stochastic' marker."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), failure_prob=1e-4, seed=42)
        def test_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("-v", "-m", "stochastic")
    result.assert_outcomes(passed=1)


def test_stochastic_test_runs_via_pytest(pytester: pytest.Pytester):
    """Verify that a basic stochastic test runs end-to-end through pytest."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42)
        def test_fair_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=1)


def test_stochastic_test_failure_via_pytest(pytester: pytest.Pytester):
    """Verify that a failing stochastic test shows the correct error."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.01, bounds=(0, 1.01), failure_prob=1e-6)
        def test_always_one():
            return 1.0
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*FAILED*"])


def test_verbose_reporting_shows_stochastic_details(pytester: pytest.Pytester):
    """Verify that verbose mode shows bound name, n, and observed value."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42)
        def test_fair_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=1)
    # Verbose output should include the method, n (used/cap), and observed value
    result.stdout.fnmatch_lines(["*PASSED*sequential, n=*/*observed=*"])


def test_verbose_reporting_without_early_stopping(pytester: pytest.Pytester):
    """With sequential=False the report names the fixed-n bound instead."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(
            expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42, sequential=False
        )
        def test_fair_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*PASSED*[[]bentkus, n=*observed=*"])
    result.stdout.no_fnmatch_line("*sequential*")


def test_verbose_reporting_on_failure(pytester: pytest.Pytester):
    """Verify that verbose mode shows stochastic details on failure."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.01, bounds=(0, 1.01), failure_prob=1e-6)
        def test_always_one():
            return 1.0
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*FAILED*n=*observed=*"])
    # The failure report carries the seed and the rejected claim.
    result.stdout.fnmatch_lines(["*seed=*incompatible with mean == 0.5*"])


def test_property_violation_is_reported_as_failure(pytester: pytest.Pytester):
    """A sample outside the declared bounds voids the guarantee and must
    fail the test with an explanation, not pass or crash obscurely."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=0)
        def test_leaky(rng):
            return 3.0 * rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*PropertyViolationError*outside the declared bounds*"])


def test_fixtures_are_injected(pytester: pytest.Pytester):
    """Stochastic tests may request fixtures like any other test; the
    fixture is resolved once and reused for every sample."""
    pytester.makepyfile("""
        import pytest
        from pytest_stochastic import stochastic_test

        SETUPS = []

        @pytest.fixture
        def dataset():
            SETUPS.append(1)
            return {"shift": 0.25, "scale": 0.5}

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=1)
        def test_with_fixture(dataset, rng, tmp_path):
            assert tmp_path.exists()
            return dataset["shift"] + dataset["scale"] * rng.random()

        def test_fixture_was_built_once():
            assert SETUPS == [1]
    """)
    result = pytester.runpytest("-v", "-p", "no:randomly")
    result.assert_outcomes(passed=2)


def test_parametrize_and_test_classes(pytester: pytest.Pytester):
    pytester.makepyfile("""
        import pytest
        from pytest_stochastic import stochastic_test

        @pytest.mark.parametrize("p", [0.45, 0.5, 0.55])
        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=2)
        def test_param(p, rng):
            return float(rng.random() < p)

        @pytest.mark.parametrize("p", [0.9])
        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=2)
        def test_param_fail(p, rng):
            return float(rng.random() < p)

        class TestGroup:
            scale = 0.5

            @stochastic_test(expected=0.25, atol=0.05, bounds=(0, 0.5), seed=3)
            def test_method(self, rng):
                return self.scale * rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=4, failed=1)
    result.stdout.fnmatch_lines(["*test_param_fail*FAILED*"])
    result.stdout.fnmatch_lines(["*TestGroup::test_method PASSED*"])


def test_tune_mode_with_fixtures_and_methods(pytester: pytest.Pytester):
    """Tune mode must call the function the same way the test does."""
    pytester.makepyfile("""
        import pytest
        from pytest_stochastic import stochastic_test

        @pytest.fixture
        def scale():
            return 0.5

        @stochastic_test(expected=0.25, atol=0.05, bounds=(0, 0.5), seed=3)
        def test_with_fixture(scale, rng):
            return scale * rng.random()

        class TestGroup:
            offset = 0.25

            @stochastic_test(expected=0.75, atol=0.05, bounds=(0, 1), seed=3)
            def test_method(self, scale, rng):
                return self.offset + scale + 0.01 * rng.random()
    """)
    result = pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=300")
    result.assert_outcomes(skipped=2)
    content = (pytester.path / ".stochastic.toml").read_text()
    assert "test_with_fixture" in content
    assert "TestGroup.test_method" in content
    assert "bounds = [0.0, 0.5]" in content


def test_stochastic_tune_option_registered(pytester: pytest.Pytester):
    """Verify that --stochastic-tune is registered as a CLI option."""
    result = pytester.runpytest("--help")
    result.stdout.fnmatch_lines(["*--stochastic-tune*"])
    result.stdout.fnmatch_lines(["*--stochastic-tune-samples*"])


def test_tune_mode_creates_toml(pytester: pytest.Pytester):
    """Verify that --stochastic-tune creates .stochastic.toml with correct schema."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42)
        def test_fair_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=500")
    # The test should be skipped (tuning replaces normal execution)
    result.assert_outcomes(skipped=1)
    # .stochastic.toml should exist
    toml_path = pytester.path / ".stochastic.toml"
    assert toml_path.exists()
    content = toml_path.read_text()
    assert "variance" in content
    assert "n_tune_samples" in content
    assert "tuned_at" in content
    assert "observed_range" in content


def test_tune_mode_output_message(pytester: pytest.Pytester):
    """Verify that tune mode reports the tuned parameters."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-6, seed=42)
        def test_fair_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=500", "-v")
    result.stdout.fnmatch_lines(["*TUNED*variance_ucb=*"])
    result.stdout.fnmatch_lines(["*Tuned parameters written to*"])


def test_marker_is_registered(pytester: pytest.Pytester):
    """The 'stochastic' marker must be registered so user suites don't get
    PytestUnknownMarkWarning (and --strict-markers doesn't error)."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), failure_prob=1e-4, seed=42)
        def test_coin(rng):
            return rng.random()
    """)
    result = pytester.runpytest("--strict-markers", "-W", "error::pytest.PytestUnknownMarkWarning")
    result.assert_outcomes(passed=1)


def test_marker_applied_to_distributional_tests(pytester: pytest.Pytester):
    pytester.makepyfile("""
        from scipy import stats
        from pytest_stochastic import distributional_test

        @distributional_test(reference=stats.norm(0, 1), n_samples=200, seed=42)
        def test_normal(rng):
            return rng.normal(0, 1)
    """)
    result = pytester.runpytest("-m", "stochastic", "--strict-markers")
    result.assert_outcomes(passed=1)


def test_stochastic_rng_fixture_reproducible_across_processes(pytester: pytest.Pytester):
    """The fixture seed is a stable digest of the node id, so two separate
    pytest processes must draw identical values."""
    pytester.makepyfile("""
        def test_record_value(stochastic_rng, tmp_path_factory):
            value = stochastic_rng.random()
            out = tmp_path_factory.getbasetemp().parent / "rng_value.txt"
            with open(out, "a") as f:
                f.write(f"{value!r}\\n")
    """)
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=1)
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=1)

    values = {
        line
        for path in pytester.path.rglob("rng_value.txt")
        for line in path.read_text().splitlines()
    }
    assert len(values) == 1


def test_tune_then_run_uses_tuned_variance(pytester: pytest.Pytester):
    """End-to-end: --stochastic-tune persists a variance whose key matches
    what the decorator looks up, so the next run sizes the test with it."""
    pytester.makepyfile(
        test_roundtrip="""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.2, bounds=(0, 1), failure_prob=1e-4, seed=42)
        def test_uniform(rng):
            return rng.random()
    """
    )
    result = pytester.runpytest_subprocess("--stochastic-tune", "--stochastic-tune-samples=5000")
    result.assert_outcomes(skipped=1)
    toml_text = (pytester.path / ".stochastic.toml").read_text()
    assert "test_roundtrip.test_uniform" in toml_text

    pytester.makepyfile(
        test_verify="""
        import test_roundtrip

        def test_bound_is_tuned():
            plan = test_roundtrip.test_uniform._stochastic_plan
            assert 1 / 12 < plan.properties["variance_tuned"] < 0.25
            # Only variance-aware bounds can beat the bounded-only ones.
            assert plan.bound.name in {"catoni", "bernstein_tuned"}
    """
    )
    result = pytester.runpytest_subprocess("-v", "test_verify.py")
    result.assert_outcomes(passed=1)


def test_configuration_error_at_import(pytester: pytest.Pytester):
    """Verify that misconfigured decorators fail at collection time."""
    pytester.makepyfile("""
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.0, rtol=0.0, bounds=(0, 1))
        def test_bad_tolerance(rng):
            return rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(errors=1)
