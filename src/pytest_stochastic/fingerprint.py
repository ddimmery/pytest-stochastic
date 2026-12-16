"""Fingerprints: skip a stochastic test whose code has not changed.

A *fingerprint* is a compact record of what a test function computes on a few
fixed seeds: its return value and any internal numbers it passes to the
injected ``fingerprint`` callable (a loss curve, the weights, ...).  It is
stored after the full test has passed.  On later runs the test first
recomputes the fingerprint; if it matches, the code under test still computes
the same thing on those seeds and the test passes without running the full
stochastic test.  If it does not match, the full test runs as usual.

Each recorded array is stored as

* a SHA-256 hash of its bytes, for an exact comparison, and
* its norm and a 16-number random projection (a linear sketch).  Because the
  sketch is linear, the sketch of the difference of two arrays is the
  difference of their sketches, so the relative distance
  ``||new - old|| / (||new|| + ||old||)`` can be estimated from the stored
  numbers alone, to within roughly +-30%.

Matching tolerates distances up to ``rtol``, so a refactor that only changes
floating-point rounding still matches while a real change does not.

What a match does and does not establish: the recorded numbers are unchanged
on the fingerprint seeds.  A change that only affects other seeds is not seen,
which is why the full test still decides whenever anything differs.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .types import ConfigurationError

__all__ = [
    "Fingerprint",
    "FingerprintRecorder",
    "FingerprintWarning",
]

#: Name of the file fingerprints are stored in, in the pytest root directory.
FINGERPRINT_FILENAME = ".stochastic-fingerprints.json"

#: Default tolerance on the relative distance between fingerprints.
DEFAULT_RTOL = 1e-9

#: Number of random projections kept per recorded array.
SKETCH_SIZE = 16

#: Arrays are projected in chunks of this many entries (bounds memory use).
_CHUNK = 1 << 16

#: Name under which a test function's return value is recorded.
RETURN_LEAF = "<return value>"

_FORMAT_VERSION = 1


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class FingerprintWarning(UserWarning):
    """A fingerprinted test ran in full: no fingerprint, or it did not match."""


@dataclass(frozen=True)
class Fingerprint:
    """Fingerprint settings for :func:`~pytest_stochastic.stochastic_test`.

    ``fingerprint=True`` on the decorator means ``Fingerprint()``.

    Parameters
    ----------
    seeds:
        Number of fixed seeds the fingerprint is computed on.  Each costs one
        call of the test function per run.  A change that affects only a
        fraction ``r`` of seeds goes unnoticed with probability ``(1 - r)``
        per seed, so more seeds catch such changes more often.
    rtol:
        Largest relative distance ``||new - old|| / (||new|| + ||old||)``
        between a recorded array and its stored counterpart that still
        counts as a match.  The default absorbs floating-point reordering;
        raise it if the code is not bit-for-bit reproducible (for example on
        GPUs), and set it to 0 to require identical bytes.
    """

    seeds: int = 1
    rtol: float = DEFAULT_RTOL

    def __post_init__(self) -> None:
        if isinstance(self.seeds, bool) or not isinstance(self.seeds, int) or self.seeds < 1:
            raise ConfigurationError(
                f"Fingerprint seeds must be a positive integer, got {self.seeds!r}"
            )
        rtol = self.rtol
        if isinstance(rtol, bool) or not isinstance(rtol, (int, float)):
            raise ConfigurationError(f"Fingerprint rtol must be a number, got {rtol!r}")
        if not (math.isfinite(rtol) and 0.0 <= rtol < 1.0):
            raise ConfigurationError(f"Fingerprint rtol must lie in [0, 1), got {rtol!r}")


def resolve_fingerprint(value: object) -> Fingerprint | None:
    """Turn the decorator's ``fingerprint=`` argument into settings (or None)."""
    if value is None or value is False:
        return None
    if value is True:
        return Fingerprint()
    if isinstance(value, Fingerprint):
        return value
    raise ConfigurationError(
        f"fingerprint must be True, False or a Fingerprint(...), got {value!r}"
    )


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _to_array(value: object, path: str) -> np.ndarray:
    """Convert one recorded value to a flat float64 array."""
    # Framework tensors (torch and the like) may need to leave the autograd
    # graph and the device first.
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"fingerprint: cannot record {path!r} ({type(value).__name__}): "
            "record numbers, arrays, or dicts / lists / tuples of them"
        ) from exc
    return array.ravel()


def _is_nested(value: object) -> bool:
    if isinstance(value, Mapping):
        return True
    if isinstance(value, (list, tuple)):
        # A list of numbers is one array; a list of arrays of different
        # shapes (a model's parameters, say) is a collection.
        try:
            np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return True
        return False
    return False


def _flatten(value: object, path: str) -> Iterator[tuple[str, np.ndarray]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _flatten(item, f"{path}/{key}")
    elif _is_nested(value):
        for i, item in enumerate(value):  # type: ignore[arg-type]
            yield from _flatten(item, f"{path}/{i}")
    else:
        yield path, _to_array(value, path)


class FingerprintRecorder:
    """The ``fingerprint`` callable passed to a test function.

    Call it with keyword arguments naming the numbers to record::

        fingerprint(loss=curve, weights=model.params)

    Values may be numbers, arrays (NumPy, or anything convertible with
    ``numpy.asarray``, including CPU tensors), or dicts, lists and tuples of
    them.  Recording the same name again appends to it, so calling
    ``fingerprint(loss=loss)`` once per training step records the whole
    curve.

    Outside the fingerprint runs (in the full stochastic test, or when
    fingerprints are off) the callable does nothing.
    """

    __slots__ = ("_active", "_leaves")

    def __init__(self, active: bool = True) -> None:
        self._active = active
        self._leaves: dict[str, list[np.ndarray]] = {}

    def __call__(self, **values: object) -> None:
        if not self._active:
            return
        for name, value in values.items():
            for path, array in _flatten(value, name):
                self._leaves.setdefault(path, []).append(array)

    def leaves(self) -> dict[str, np.ndarray]:
        """The recorded arrays, flattened, with repeated names concatenated."""
        return {
            path: parts[0] if len(parts) == 1 else np.concatenate(parts)
            for path, parts in self._leaves.items()
        }


#: Shared do-nothing recorder for calls whose numbers are not recorded.
NULL_RECORDER = FingerprintRecorder(active=False)


# ---------------------------------------------------------------------------
# Sketches
# ---------------------------------------------------------------------------

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_SHIFTS = np.arange(SKETCH_SIZE, dtype=np.uint64)


def _path_seed(path: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.blake2b(path.encode(), digest_size=8).digest(), "big"))


def _signs(seed: np.uint64, start: int, count: int) -> np.ndarray:
    """Random +-1 projection rows for entries ``start .. start+count-1``.

    Entry ``i`` gets the bits of ``splitmix64(i * golden + seed)``.  The
    stream depends only on the leaf name and the entry index (not on NumPy's
    random generators or on how the array is chunked), so sketches recorded
    on one machine or NumPy version compare with those of another.
    """
    z = np.arange(start, start + count, dtype=np.uint64) * _GOLDEN + seed
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    z = z ^ (z >> np.uint64(31))
    bits = (z[:, None] >> _SHIFTS) & np.uint64(1)
    return 1.0 - 2.0 * bits.astype(np.float64)


@dataclass(frozen=True)
class LeafSketch:
    """What is stored about one recorded array."""

    size: int
    sha256: str
    norm: float
    nonfinite: int
    nonfinite_sha256: str | None
    sketch: tuple[float, ...]

    def to_json(self) -> dict[str, object]:
        out: dict[str, object] = {
            "size": self.size,
            "sha256": self.sha256,
            "norm": self.norm,
            "nonfinite": self.nonfinite,
            "sketch": list(self.sketch),
        }
        if self.nonfinite_sha256 is not None:
            out["nonfinite_sha256"] = self.nonfinite_sha256
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LeafSketch:
        sketch = tuple(float(v) for v in data["sketch"])
        if len(sketch) != SKETCH_SIZE:
            raise ValueError("sketch has the wrong length")
        nonfinite_sha = data.get("nonfinite_sha256")
        return cls(
            size=int(data["size"]),
            sha256=str(data["sha256"]),
            norm=float(data["norm"]),
            nonfinite=int(data["nonfinite"]),
            nonfinite_sha256=None if nonfinite_sha is None else str(nonfinite_sha),
            sketch=sketch,
        )


def sketch_array(path: str, array: np.ndarray) -> LeafSketch:
    """Hash and sketch one flat float64 array recorded under *path*."""
    array = np.ascontiguousarray(array, dtype="<f8").ravel()
    finite = np.isfinite(array)
    n_bad = int(array.size - np.count_nonzero(finite))
    bad_sha = None
    values = array
    if n_bad:
        bad_sha = hashlib.sha256(np.packbits(~finite).tobytes()).hexdigest()
        values = np.where(finite, array, 0.0)
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    norm = peak * float(np.linalg.norm(values / peak)) if peak > 0 else 0.0
    seed = _path_seed(path)
    sketch = np.zeros(SKETCH_SIZE)
    for start in range(0, values.size, _CHUNK):
        chunk = values[start : start + _CHUNK]
        sketch += chunk @ _signs(seed, start, len(chunk))
    return LeafSketch(
        size=int(array.size),
        sha256=hashlib.sha256(array.tobytes()).hexdigest(),
        norm=norm,
        nonfinite=n_bad,
        nonfinite_sha256=bad_sha,
        sketch=tuple(float(v) for v in sketch),
    )


def leaf_distance(old: LeafSketch, new: LeafSketch) -> float:
    """Estimated ``||new - old|| / (||new|| + ||old||)``; ``inf`` if not comparable.

    Identical bytes give exactly 0.  Arrays of different sizes, or with
    non-finite values in different places, are infinitely far apart.
    """
    if old.size != new.size:
        return math.inf
    if old.sha256 == new.sha256:
        return 0.0
    if old.nonfinite != new.nonfinite or old.nonfinite_sha256 != new.nonfinite_sha256:
        return math.inf
    scale = old.norm + new.norm
    if scale == 0.0:
        return 0.0  # both all zeros (e.g. 0.0 vs -0.0)
    # Scale first so that huge values cannot overflow.
    diff = np.asarray(old.sketch) / scale - np.asarray(new.sketch) / scale
    # E[(s . d)^2] = ||d||^2 for random +-1 signs s.
    return float(np.linalg.norm(diff) / math.sqrt(SKETCH_SIZE))


RunSketch = dict[str, LeafSketch]


def sketch_run(value: float, leaves: Mapping[str, np.ndarray]) -> RunSketch:
    """Sketch one fingerprint run: its recorded arrays and its return value."""
    run = {path: sketch_array(path, array) for path, array in leaves.items()}
    run[RETURN_LEAF] = sketch_array(RETURN_LEAF, np.array([value]))
    return run


@dataclass(frozen=True)
class Comparison:
    """How far a fresh fingerprint is from the stored one."""

    distance: float
    #: The first recorded array (in recording order) further than ``rtol``.
    first_difference: str | None = None
    #: Why the fingerprints are not comparable at all, if they are not.
    reason: str | None = None

    def matches(self, rtol: float) -> bool:
        return self.reason is None and self.distance <= rtol


def compare_runs(old: list[RunSketch], new: list[RunSketch], rtol: float) -> Comparison:
    """Compare fingerprint runs seed by seed; the distance is the largest leaf distance."""
    if len(old) != len(new):
        return Comparison(math.inf, reason="the number of fingerprint seeds changed")
    worst = 0.0
    first: str | None = None
    for old_run, new_run in zip(old, new, strict=True):
        for path in new_run:
            if path not in old_run:
                return Comparison(math.inf, path, reason=f"{path!r} is newly recorded")
        for path in old_run:
            if path not in new_run:
                return Comparison(math.inf, path, reason=f"{path!r} is no longer recorded")
        for path, new_leaf in new_run.items():
            d = leaf_distance(old_run[path], new_leaf)
            if d > rtol and first is None:
                first = path
            worst = max(worst, d)
    return Comparison(worst, first)


# ---------------------------------------------------------------------------
# The fingerprint file
# ---------------------------------------------------------------------------


@dataclass
class StoredFingerprint:
    """The stored fingerprint of one test."""

    claim: str
    seeds: list[int]
    runs: list[RunSketch]
    recorded: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "claim": self.claim,
            "seeds": self.seeds,
            "runs": [{path: leaf.to_json() for path, leaf in run.items()} for run in self.runs],
            "recorded": self.recorded,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> StoredFingerprint:
        return cls(
            claim=str(data["claim"]),
            seeds=[int(s) for s in data["seeds"]],
            runs=[
                {str(p): LeafSketch.from_json(leaf) for p, leaf in run.items()}
                for run in data["runs"]
            ],
            recorded={str(k): str(v) for k, v in dict(data.get("recorded", {})).items()},
        )


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def load_fingerprints(path: Path) -> dict[str, StoredFingerprint]:
    """Read the fingerprint file; unreadable entries are skipped with a warning."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tests = data["tests"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        warnings.warn(f"Ignoring unreadable fingerprint file {path}: {exc}", stacklevel=2)
        return {}
    out: dict[str, StoredFingerprint] = {}
    for node_id, entry in tests.items():
        try:
            out[str(node_id)] = StoredFingerprint.from_json(entry)
        except (KeyError, TypeError, ValueError) as exc:
            warnings.warn(f"Ignoring the stored fingerprint of {node_id}: {exc}", stacklevel=2)
    return out


def _default_mode() -> int:
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on *path* where the platform supports it.

    The lock file lives in the temporary directory, so it never shows up in
    the project.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        yield
        return
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
    lock = Path(tempfile.gettempdir()) / f"pytest-stochastic-{digest}.lock"
    with open(lock, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def save_fingerprints(path: Path, updates: Mapping[str, StoredFingerprint]) -> None:
    """Merge *updates* into the fingerprint file (atomically, under a lock)."""
    with _locked(path):
        merged = {node_id: entry.to_json() for node_id, entry in load_fingerprints(path).items()}
        merged.update({node_id: entry.to_json() for node_id, entry in updates.items()})
        # One line per test: small diffs, and merge conflicts only where two
        # branches changed the same test.
        lines = [
            f"  {json.dumps(node_id)}: {json.dumps(merged[node_id], sort_keys=True)}"
            for node_id in sorted(merged)
        ]
        text = (
            f'{{\n "version": {_FORMAT_VERSION},\n "tests": {{\n' + ",\n".join(lines) + "\n }\n}"
        )
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
            # mkstemp creates the file private to its owner; give it the
            # permissions an ordinary new file (or the file it replaces) has.
            os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else _default_mode())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise


# ---------------------------------------------------------------------------
# Session state (set by the pytest plugin)
# ---------------------------------------------------------------------------


class FingerprintSession:
    """Fingerprint state for one pytest session."""

    def __init__(self, root: Path, update: bool) -> None:
        self.path = root / FINGERPRINT_FILENAME
        self.update = update
        self._stored: dict[str, StoredFingerprint] | None = None
        self.pending: dict[str, StoredFingerprint] = {}

    def stored(self, node_id: str) -> StoredFingerprint | None:
        if self._stored is None:
            self._stored = load_fingerprints(self.path)
        return self._stored.get(node_id)

    def stage(self, node_id: str, entry: StoredFingerprint) -> None:
        self.pending[node_id] = entry

    def flush(self) -> Path | None:
        if not self.pending:
            return None
        save_fingerprints(self.path, self.pending)
        if self._stored is not None:
            self._stored.update(self.pending)
        self.pending = {}
        return self.path


_session: FingerprintSession | None = None
_current_node_id: str | None = None


def configure_session(session: FingerprintSession | None) -> None:
    global _session
    _session = session


def current_session() -> FingerprintSession | None:
    return _session


def set_current_node_id(node_id: str | None) -> None:
    global _current_node_id
    _current_node_id = node_id


def current_node_id() -> str | None:
    return _current_node_id


# ---------------------------------------------------------------------------
# Computing fingerprints
# ---------------------------------------------------------------------------


def claim_key(config: object, properties: Mapping[str, object]) -> str:
    """A digest of the claim: a stored fingerprint vouches for this claim only."""
    fields = {
        name: getattr(config, name, None)
        for name in ("expected", "tol", "side", "failure_prob", "miss_prob")
    }
    text = repr(sorted(fields.items())) + repr(sorted((k, repr(v)) for k, v in properties.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def compute_runs(
    draw: Callable[[np.random.Generator, FingerprintRecorder], float],
    seeds: list[int],
) -> tuple[list[RunSketch], list[float]]:
    """Run the test function once per fingerprint seed and sketch each run.

    *draw* calls the test function with the given generator and recorder and
    returns its (validated) scalar result.  Returns the sketches and the
    return values.
    """
    runs, values = [], []
    for seed in seeds:
        recorder = FingerprintRecorder()
        value = draw(np.random.default_rng(seed), recorder)
        runs.append(sketch_run(value, recorder.leaves()))
        values.append(value)
    return runs, values


def new_entry(claim: str, seeds: list[int], runs: list[RunSketch]) -> StoredFingerprint:
    return StoredFingerprint(claim=claim, seeds=list(seeds), runs=runs, recorded=_environment())


def describe(comparison: Comparison) -> str:
    """A short human-readable account of a mismatch."""
    if comparison.reason is not None:
        return comparison.reason
    where = f" at {comparison.first_difference!r}" if comparison.first_difference else ""
    return f"relative distance {comparison.distance:.2g}{where}"
