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
    """End-to-end: --stochastic-tune profiles the test, and the next run
    sizes it with the persisted variance."""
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
    assert '[tests."test_roundtrip.test_uniform"]' in toml_text
    assert '"test_roundtrip.py::test_uniform" = ' in toml_text

    pytester.makepyfile(
        test_verify="""
        from test_roundtrip import test_uniform as tuned

        def test_bound_is_tuned():
            plan = tuned._stochastic_plan
            assert 1 / 12 < plan.properties["variance_tuned"] < 0.25
            # Only variance-aware bounds can beat the bounded-only ones.
            assert plan.bound.name in {"catoni", "bernstein_tuned"}
            assert plan.n_max < tuned._stochastic_base_plan.n_max
    """
    )
    result = pytester.runpytest_subprocess("-v", "-W", "error")
    result.assert_outcomes(passed=2)


_PARAMETRIZED = """
    import pytest
    from pytest_stochastic import stochastic_test

    # One function, two tests with very different spread; the mean equals
    # `expected` for both, so neither may fail.
    @pytest.mark.parametrize("scale", {scales})
    @stochastic_test(expected=0.0, atol=0.05, bounds=(-1, 1), failure_prob=1e-6, seed=7)
    def test_param(rng, scale):
        return scale * rng.choice([-1.0, 1.0])

    def test_inspect():
        plan = test_param._stochastic_plan
        print("TUNED", plan.properties.get("variance_tuned"), plan.n_max)
"""


def _tuned_line(result: pytest.RunResult) -> tuple[float | None, int]:
    (line,) = [ln for ln in result.stdout.lines if "TUNED " in ln]
    variance, n_max = line.split("TUNED ")[1].split()
    return (None if variance == "None" else float(variance)), int(n_max)


def test_parametrized_tests_are_profiled_separately(pytester: pytest.Pytester):
    """Parametrizations share a function but not a distribution.  The
    variance of the last one profiled must not be applied to the others:
    here that would be 1e-4 standing in for a true variance of 1, and the
    wide test would fail most of the time while promising 1e-6."""
    pytester.makepyfile(test_param=_PARAMETRIZED.format(scales="[1.0, 0.01]"))
    result = pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=4000")
    result.assert_outcomes(skipped=2, passed=1)
    toml_text = (pytester.path / ".stochastic.toml").read_text()
    assert '"test_param.py::test_param[1.0]" = ' in toml_text
    assert '"test_param.py::test_param[0.01]" = ' in toml_text

    result = pytester.runpytest("-s", "-W", "error")
    result.assert_outcomes(passed=3)
    variance, _ = _tuned_line(result)
    assert variance is not None and variance >= 1.0  # the wide variant's, not 1e-4


def test_only_collected_parametrizations_count(pytester: pytest.Pytester):
    """Running the narrow parametrization alone may use its own profile."""
    pytester.makepyfile(test_param=_PARAMETRIZED.format(scales="[1.0, 0.01]"))
    pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=4000")
    result = pytester.runpytest(
        "-s", "-W", "error", "test_param.py::test_param[0.01]", "test_param.py::test_inspect"
    )
    result.assert_outcomes(passed=2)
    variance, _ = _tuned_line(result)
    assert variance is not None and variance < 0.1  # nowhere near the wide variant's 1


def test_unprofiled_parametrization_disables_the_tuned_variance(pytester: pytest.Pytester):
    """A parametrization added after tuning has an unknown variance: the
    function goes back to its declared properties, with a warning."""
    pytester.makepyfile(test_param=_PARAMETRIZED.format(scales="[0.01]"))
    pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=4000")
    result = pytester.runpytest("-s")
    assert _tuned_line(result)[0] is not None

    pytester.makepyfile(test_param=_PARAMETRIZED.format(scales="[0.01, 1.0]"))
    result = pytester.runpytest("-s")
    result.assert_outcomes(passed=3, warnings=2)
    result.stdout.fnmatch_lines(
        ["*Ignoring the tuned variance for test_param: *test_param?1.0? has not been profiled*"]
    )
    assert _tuned_line(result)[0] is None

    # Re-tuning only the new one completes the profile.
    result = pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=4000", "-k", "1.0")
    result.assert_outcomes(skipped=1, deselected=2)
    result = pytester.runpytest("-s", "-W", "error")
    result.assert_outcomes(passed=3)
    variance, _ = _tuned_line(result)
    assert variance is not None and variance >= 1.0


def test_parametrized_fixtures_and_inherited_methods_are_variants(pytester: pytest.Pytester):
    pytester.makepyfile(
        test_variants="""
        import pytest
        from pytest_stochastic import stochastic_test

        @pytest.fixture(params=[0.1, 1.0])
        def scale(request):
            return request.param

        @stochastic_test(expected=0.0, atol=0.1, bounds=(-1, 1), seed=1)
        def test_fixture(rng, scale):
            return scale * rng.uniform(-1, 1)

        class Base:
            width = 0.1

            @stochastic_test(expected=0.0, atol=0.1, bounds=(-1, 1), seed=1)
            def test_method(self, rng):
                return self.width * rng.uniform(-1, 1)

        class TestNarrow(Base):
            pass

        class TestWide(Base):
            width = 1.0
    """
    )
    result = pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=2000")
    result.assert_outcomes(skipped=4)
    import tomllib

    tests = tomllib.loads((pytester.path / ".stochastic.toml").read_text())["tests"]
    assert set(tests["test_variants.test_fixture"]["variants"]) == {
        "test_variants.py::test_fixture[0.1]",
        "test_variants.py::test_fixture[1.0]",
    }
    methods = tests["test_variants.Base.test_method"]["variants"]
    assert set(methods) == {
        "test_variants.py::TestNarrow::test_method",
        "test_variants.py::TestWide::test_method",
    }
    narrow = methods["test_variants.py::TestNarrow::test_method"]
    wide = methods["test_variants.py::TestWide::test_method"]
    assert narrow < wide
    assert tests["test_variants.Base.test_method"]["variance"] == wide

    result = pytester.runpytest("-W", "error")
    result.assert_outcomes(passed=4)


def test_same_named_test_in_another_module_gets_no_tuned_variance(pytester: pytest.Pytester):
    """A profile belongs to one function.  A test that merely shares its
    name (here: with fifty times the spread) must not inherit it."""
    narrow = """
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.0, atol=0.05, bounds=(-1, 1), failure_prob=1e-6, seed=3)
        def test_shared_name(rng):
            return {scale} * rng.choice([-1.0, 1.0])

        def test_inspect():
            plan = test_shared_name._stochastic_plan
            print("TUNED", plan.properties.get("variance_tuned"), plan.n_max)
    """
    pytester.makepyfile(test_a=narrow.format(scale=0.02))
    pytester.runpytest("--stochastic-tune", "--stochastic-tune-samples=4000")
    pytester.makepyfile(test_b=narrow.format(scale=1.0))

    result = pytester.runpytest("-s", "-W", "error", "test_b.py")
    result.assert_outcomes(passed=2)
    assert _tuned_line(result)[0] is None
    result = pytester.runpytest("-s", "-W", "error", "test_a.py")
    result.assert_outcomes(passed=2)
    assert _tuned_line(result)[0] is not None


def test_report_of_an_erroring_parametrization_is_not_stale(pytester: pytest.Pytester):
    """The details shown for a test must be its own: a parametrization that
    raises (or skips) must not be reported with the sample count and
    estimate of the one that ran before it."""
    pytester.makepyfile("""
        import pytest
        from pytest_stochastic import stochastic_test

        @pytest.mark.parametrize("mode", ["good", "raises", "out_of_bounds", "skips"])
        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), failure_prob=1e-6, seed=1)
        def test_modes(rng, mode):
            if mode == "raises":
                raise ValueError("boom")
            if mode == "out_of_bounds":
                return 7.0
            if mode == "skips":
                pytest.skip("not today")
            return rng.random()
    """)
    result = pytester.runpytest("-v")
    result.assert_outcomes(passed=1, failed=2, skipped=1)
    result.stdout.fnmatch_lines(["*test_modes?good? PASSED ?sequential, n=*"])
    lines = [ln for ln in result.stdout.lines if "test_modes[" in ln and "::" in ln]
    stale = [ln for ln in lines if "good" not in ln and "observed=" in ln]
    assert not stale, stale
    assert "Stochastic Test Details" not in result.stdout.str()


def test_pytest_fail_and_skip_inside_the_test_function(pytester: pytest.Pytester):
    pytester.makepyfile("""
        import pytest
        from pytest_stochastic import stochastic_test

        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=1)
        def test_skips(rng):
            pytest.skip("resource gone")

        @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), seed=1)
        def test_fails(rng):
            pytest.fail("invariant broken")
    """)
    result = pytester.runpytest("-rs")
    result.assert_outcomes(skipped=1, failed=1)
    result.stdout.fnmatch_lines(["*resource gone*"])
    result.stdout.fnmatch_lines(["*invariant broken*"])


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
