"""Tests for fingerprints: recording, sketches, storage and the pytest flow."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pytest_stochastic import ConfigurationError, Fingerprint, stochastic_test
from pytest_stochastic.fingerprint import (
    FINGERPRINT_FILENAME,
    RETURN_LEAF,
    SKETCH_SIZE,
    FingerprintRecorder,
    LeafSketch,
    StoredFingerprint,
    compare_runs,
    leaf_distance,
    load_fingerprints,
    resolve_fingerprint,
    save_fingerprints,
    sketch_array,
    sketch_run,
)
from pytest_stochastic.runtime import bind_sampler

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestSettings:
    def test_resolve(self):
        assert resolve_fingerprint(False) is None
        assert resolve_fingerprint(None) is None
        assert resolve_fingerprint(True) == Fingerprint()
        settings = Fingerprint(seeds=3, rtol=1e-6)
        assert resolve_fingerprint(settings) is settings

    @pytest.mark.parametrize("value", ["yes", 1, 0.5])
    def test_resolve_rejects_other_values(self, value):
        with pytest.raises(ConfigurationError):
            resolve_fingerprint(value)

    @pytest.mark.parametrize("seeds", [0, -1, 1.5, True])
    def test_rejects_bad_seeds(self, seeds):
        with pytest.raises(ConfigurationError):
            Fingerprint(seeds=seeds)

    @pytest.mark.parametrize("rtol", [-1e-9, 1.0, math.nan, math.inf, "0"])
    def test_rejects_bad_rtol(self, rtol):
        with pytest.raises(ConfigurationError):
            Fingerprint(rtol=rtol)

    def test_decorator_validates_at_decoration_time(self):
        with pytest.raises(ConfigurationError):
            stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), fingerprint="yes")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Stands in for a framework tensor that must be detached and moved."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.steps: list[str] = []

    def detach(self):
        self.steps.append("detach")
        return self

    def cpu(self):
        self.steps.append("cpu")
        return self.values


class TestRecorder:
    def test_flattens_nested_values(self):
        record = FingerprintRecorder()
        record(
            loss=[3.0, 2.0, 1.0],
            weights={"w": np.ones((2, 2)), "b": 0.5},
            layers=[np.zeros(3), np.ones(2)],
        )
        leaves = record.leaves()
        assert sorted(leaves) == ["layers/0", "layers/1", "loss", "weights/b", "weights/w"]
        np.testing.assert_array_equal(leaves["loss"], [3.0, 2.0, 1.0])
        assert leaves["weights/w"].shape == (4,)

    def test_repeated_names_concatenate(self):
        record = FingerprintRecorder()
        for loss in (3.0, 2.0, 1.0):
            record(loss=loss)
        np.testing.assert_array_equal(record.leaves()["loss"], [3.0, 2.0, 1.0])

    def test_detaches_tensors(self):
        tensor = _FakeTensor([1.0, 2.0])
        record = FingerprintRecorder()
        record(t=tensor)
        assert tensor.steps == ["detach", "cpu"]
        np.testing.assert_array_equal(record.leaves()["t"], [1.0, 2.0])

    def test_rejects_non_numbers(self):
        record = FingerprintRecorder()
        with pytest.raises(TypeError, match="cannot record 'name'"):
            record(name="abc")

    def test_inactive_recorder_records_nothing(self):
        record = FingerprintRecorder(active=False)
        record(loss=1.0)
        assert record.leaves() == {}

    def test_injected_only_when_requested(self):
        record = FingerprintRecorder()
        rng = np.random.default_rng(0)

        def wants(rng, fingerprint):
            return fingerprint

        def does_not_want(rng):
            return None

        assert bind_sampler(wants, rng, recorder=record)() is record
        assert bind_sampler(does_not_want, rng, recorder=record)() is None
        # Without a recorder the function still gets a callable that does nothing.
        default = bind_sampler(wants, rng)()
        assert isinstance(default, FingerprintRecorder)
        default(loss=1.0)
        assert default.leaves() == {}


# ---------------------------------------------------------------------------
# Sketches
# ---------------------------------------------------------------------------


class TestSketch:
    def test_identical_arrays_are_at_distance_zero(self):
        x = np.random.default_rng(1).normal(size=1000)
        assert leaf_distance(sketch_array("x", x), sketch_array("x", x.copy())) == 0.0

    def test_rounding_noise_is_tiny_and_real_changes_are_not(self):
        x = np.random.default_rng(2).normal(size=1000)
        base = sketch_array("x", x)
        noise = leaf_distance(base, sketch_array("x", x * (1 + 1e-15)))
        change = leaf_distance(base, sketch_array("x", x + 1e-3))
        assert 0 < noise < 1e-12
        assert change > 1e-5

    def test_estimates_the_relative_distance(self):
        rng = np.random.default_rng(3)
        ratios = []
        for _ in range(200):
            x = rng.normal(size=500)
            y = x + rng.normal(scale=0.1, size=500)
            exact = np.linalg.norm(x - y) / (np.linalg.norm(x) + np.linalg.norm(y))
            ratios.append(leaf_distance(sketch_array("x", x), sketch_array("x", y)) / exact)
        # The estimate is sqrt(chi^2_16 / 16) times the truth.
        assert 0.9 < np.mean(ratios) < 1.05
        assert min(ratios) > 0.4
        assert max(ratios) < 1.7

    def test_chunking_does_not_change_the_sketch(self):
        from pytest_stochastic import fingerprint as fp

        x = np.random.default_rng(4).normal(size=fp._CHUNK + 123)
        whole = np.zeros(SKETCH_SIZE)
        seed = fp._path_seed("x")
        whole += x @ fp._signs(seed, 0, x.size)
        np.testing.assert_allclose(sketch_array("x", x).sketch, whole, rtol=1e-12)

    def test_sketch_is_stable_across_versions(self):
        """Stored fingerprints must stay comparable: pin the projection."""
        sketch = sketch_array("loss", np.arange(1.0, 6.0))
        assert sketch.size == 5
        assert sketch.norm == pytest.approx(math.sqrt(55.0))
        assert sketch.sha256 == (
            "6e7e65f121d43ef964a485243ab2aecb44aeef35ba0f29d726e89b78061f307c"
        )
        assert sketch.sketch[:4] == pytest.approx(PINNED_SKETCH)

    def test_size_and_nonfinite_changes_are_infinitely_far(self):
        x = np.arange(5.0)
        base = sketch_array("x", x)
        assert leaf_distance(base, sketch_array("x", np.arange(6.0))) == math.inf
        y = x.copy()
        y[2] = np.nan
        assert leaf_distance(base, sketch_array("x", y)) == math.inf
        z = x.copy()
        z[3] = np.nan
        assert leaf_distance(sketch_array("x", y), sketch_array("x", z)) == math.inf
        # The same non-finite pattern with the same values is a match.
        assert leaf_distance(sketch_array("x", y), sketch_array("x", y.copy())) == 0.0

    def test_huge_values_do_not_overflow(self):
        x = np.full(10, 1e300)
        sketch = sketch_array("x", x)
        assert math.isfinite(sketch.norm)
        assert leaf_distance(sketch, sketch_array("x", x * (1 + 1e-12))) < 1e-9

    def test_zero_arrays(self):
        assert leaf_distance(sketch_array("x", np.zeros(3)), sketch_array("x", -np.zeros(3))) == 0

    def test_json_round_trip(self):
        sketch = sketch_array("x", np.array([1.0, np.inf, 3.0]))
        assert LeafSketch.from_json(json.loads(json.dumps(sketch.to_json()))) == sketch


# The first four entries of sketch_array("loss", [1, 2, 3, 4, 5]).sketch.
PINNED_SKETCH = (-3.0, -9.0, -9.0, -9.0)


class TestCompare:
    def test_match(self):
        run = sketch_run(0.5, {"loss": np.arange(3.0)})
        assert run[RETURN_LEAF].size == 1
        comparison = compare_runs([run], [run], 0.0)
        assert comparison.matches(0.0) and comparison.distance == 0.0

    def test_names_the_first_differing_leaf(self):
        old = sketch_run(0.5, {"a": np.arange(3.0), "b": np.arange(3.0)})
        new = sketch_run(0.5, {"a": np.arange(3.0), "b": np.arange(3.0) + 1})
        comparison = compare_runs([old], [new], 1e-9)
        assert not comparison.matches(1e-9)
        assert comparison.first_difference == "b"

    def test_changed_leaves_and_seed_counts(self):
        old = sketch_run(0.5, {"a": np.arange(3.0)})
        assert "newly recorded" in str(
            compare_runs(
                [old], [sketch_run(0.5, {"a": np.arange(3.0), "b": np.ones(1)})], 0
            ).reason
        )
        assert "no longer recorded" in str(compare_runs([old], [sketch_run(0.5, {})], 0).reason)
        assert "seeds" in str(compare_runs([old], [old, old], 0).reason)


class TestStorage:
    def test_save_merges_and_round_trips(self, tmp_path: Path):
        path = tmp_path / FINGERPRINT_FILENAME
        first = StoredFingerprint("c1", [0], [sketch_run(0.1, {"a": np.arange(3.0)})])
        second = StoredFingerprint("c2", [0, 1], [sketch_run(0.2, {}), sketch_run(0.3, {})])
        save_fingerprints(path, {"t::a": first})
        save_fingerprints(path, {"t::b": second})
        loaded = load_fingerprints(path)
        assert loaded["t::a"].runs == first.runs and loaded["t::a"].claim == "c1"
        assert loaded["t::b"].seeds == [0, 1]
        # One line per test, so that diffs and merge conflicts stay per test.
        lines = path.read_text().splitlines()
        assert sum(line.startswith('  "t::') for line in lines) == 2

    def test_unreadable_files_and_entries_are_skipped(self, tmp_path: Path):
        path = tmp_path / FINGERPRINT_FILENAME
        path.write_text("not json")
        with pytest.warns(UserWarning, match="unreadable"):
            assert load_fingerprints(path) == {}
        path.write_text(json.dumps({"version": 1, "tests": {"t::a": {"claim": "x"}}}))
        with pytest.warns(UserWarning, match="t::a"):
            assert load_fingerprints(path) == {}


# ---------------------------------------------------------------------------
# The pytest flow
# ---------------------------------------------------------------------------

TEST_FILE = """
    import json, os
    import numpy as np
    from pytest_stochastic import Fingerprint, stochastic_test

    SHIFT = float(os.environ.get("SHIFT", "0"))

    @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), fingerprint={fingerprint})
    def test_mean(rng, fingerprint):
        with open("calls.txt", "a") as f:
            f.write("x")
        x = rng.random(20)
        fingerprint(curve=np.cumsum(x) + SHIFT)
        return float(x.mean())
"""


def _calls(pytester: pytest.Pytester) -> int:
    path = pytester.path / "calls.txt"
    count = len(path.read_text()) if path.exists() else 0
    path.unlink(missing_ok=True)
    return count


class TestPytestFlow:
    def _make(self, pytester: pytest.Pytester, fingerprint: str = "True") -> None:
        pytester.makepyfile(test_fp=TEST_FILE.replace("{fingerprint}", fingerprint))

    def test_update_then_pass_on_the_fingerprint(self, pytester: pytest.Pytester):
        self._make(pytester, "Fingerprint(seeds=2)")
        result = pytester.runpytest("-v", "--stochastic-update-fingerprints")
        result.assert_outcomes(passed=1)
        result.stdout.fnmatch_lines(["*Fingerprints of 1 test(s) written to*"])
        assert (pytester.path / FINGERPRINT_FILENAME).exists()
        _calls(pytester)

        result = pytester.runpytest("-v")
        result.assert_outcomes(passed=1)
        result.stdout.fnmatch_lines(["*PASSED*fingerprint, n=2, distance=0*"])
        assert _calls(pytester) == 2

    def test_no_fingerprint_runs_the_full_test_and_warns(self, pytester: pytest.Pytester):
        self._make(pytester)
        result = pytester.runpytest("-v")
        result.assert_outcomes(passed=1, warnings=1)
        result.stdout.fnmatch_lines(["*PASSED*sequential*", "*no fingerprint is stored*"])
        assert not (pytester.path / FINGERPRINT_FILENAME).exists()

    def test_a_change_runs_the_full_test(self, pytester: pytest.Pytester, monkeypatch):
        self._make(pytester)
        pytester.runpytest("--stochastic-update-fingerprints").assert_outcomes(passed=1)
        before = (pytester.path / FINGERPRINT_FILENAME).read_text()
        monkeypatch.setenv("SHIFT", "1e-3")
        result = pytester.runpytest("-v")
        result.assert_outcomes(passed=1, warnings=1)
        result.stdout.fnmatch_lines(["*PASSED*sequential*", "*fingerprint changed*'curve'*"])
        # CI never writes fingerprints.
        assert (pytester.path / FINGERPRINT_FILENAME).read_text() == before

    def test_rounding_noise_still_matches(self, pytester: pytest.Pytester, monkeypatch):
        self._make(pytester)
        pytester.runpytest("--stochastic-update-fingerprints").assert_outcomes(passed=1)
        monkeypatch.setenv("SHIFT", "1e-14")
        result = pytester.runpytest("-v")
        result.stdout.fnmatch_lines(["*PASSED*fingerprint, n=1*"])

    def test_a_changed_claim_runs_the_full_test(self, pytester: pytest.Pytester):
        self._make(pytester)
        pytester.runpytest("--stochastic-update-fingerprints").assert_outcomes(passed=1)
        source = (pytester.path / "test_fp.py").read_text()
        # (A different length, so Python cannot reuse the cached bytecode.)
        (pytester.path / "test_fp.py").write_text(source.replace("atol=0.1", "atol=0.15"))
        result = pytester.runpytest("-v")
        result.stdout.fnmatch_lines(["*PASSED*sequential*", "*the claim changed*"])

    def test_update_keeps_an_unchanged_fingerprint(self, pytester: pytest.Pytester):
        self._make(pytester)
        pytester.runpytest("--stochastic-update-fingerprints").assert_outcomes(passed=1)
        path = pytester.path / FINGERPRINT_FILENAME
        path.write_text(path.read_text().replace('"numpy"', '"numpy_"'))
        result = pytester.runpytest("--stochastic-update-fingerprints")
        result.assert_outcomes(passed=1)
        assert '"numpy_"' in path.read_text()  # not rewritten

    def test_failing_test_stores_nothing(self, pytester: pytest.Pytester):
        pytester.makepyfile(
            test_fp="""
            from pytest_stochastic import stochastic_test

            @stochastic_test(expected=0.9, atol=0.05, bounds=(0, 1), fingerprint=True)
            def test_mean(rng, fingerprint):
                return rng.random()
            """
        )
        result = pytester.runpytest("--stochastic-update-fingerprints")
        result.assert_outcomes(failed=1)
        assert not (pytester.path / FINGERPRINT_FILENAME).exists()

    def test_nondeterministic_test_is_not_stored(self, pytester: pytest.Pytester):
        pytester.makepyfile(
            test_fp="""
            import numpy as np
            from pytest_stochastic import stochastic_test

            OTHER = np.random.default_rng()

            @stochastic_test(expected=0.5, atol=0.1, bounds=(0, 1), fingerprint=True)
            def test_mean(rng, fingerprint):
                x = OTHER.random(20)
                fingerprint(x=x)
                return float(x.mean())
            """
        )
        result = pytester.runpytest("--stochastic-update-fingerprints")
        result.assert_outcomes(passed=1, warnings=1)
        result.stdout.fnmatch_lines(["*two runs on the same seed differ*"])
        assert not (pytester.path / FINGERPRINT_FILENAME).exists()

    def test_fingerprint_off_still_injects_a_recorder(self, pytester: pytest.Pytester):
        self._make(pytester, "False")
        result = pytester.runpytest("-v", "--stochastic-update-fingerprints")
        result.assert_outcomes(passed=1)
        assert not (pytester.path / FINGERPRINT_FILENAME).exists()

    def test_parametrized_tests_have_their_own_fingerprints(self, pytester: pytest.Pytester):
        pytester.makepyfile(
            test_fp="""
            import pytest
            from pytest_stochastic import stochastic_test

            @pytest.mark.parametrize("scale", [1.0, 0.5])
            @stochastic_test(expected=0.5, atol=0.3, bounds=(0, 1), fingerprint=True)
            def test_mean(rng, fingerprint, scale):
                return scale * rng.random()
            """
        )
        pytester.runpytest("--stochastic-update-fingerprints").assert_outcomes(passed=2)
        stored = load_fingerprints(pytester.path / FINGERPRINT_FILENAME)
        assert sorted(stored) == ["test_fp.py::test_mean[0.5]", "test_fp.py::test_mean[1.0]"]
        result = pytester.runpytest("-v")
        result.stdout.fnmatch_lines(["*PASSED*fingerprint*", "*PASSED*fingerprint*"])
