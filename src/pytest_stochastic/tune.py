"""Tune mode for stochastic tests.

When ``--stochastic-tune`` is passed to pytest, each stochastic test is run
``n_tune`` times (default 50,000).  The framework computes a rigorous upper
confidence bound on the variance and persists the result to
``.stochastic.toml`` so that subsequent test runs can use tighter bounds.

A decorated function can stand for several tests -- one per parametrization,
per value of a parametrized fixture, per class inheriting it -- and each of
them may have a different distribution.  Every collected test (*variant*,
identified by its pytest node id) is therefore profiled separately, and a
later run uses the tuned variance only for variants that were profiled.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from .runtime import bind_sampler, enforce_bounds, make_rng, to_scalar

#: Default confidence for the variance UCB.  The UCB failing is an extra
#: source of test flakiness on top of each test's ``failure_prob`` (total
#: failure probability <= failure_prob + confidence), so it defaults to the
#: same order as the default failure_prob.
DEFAULT_TUNE_CONFIDENCE = 1e-8


@dataclass
class TuneResult:
    """Result of tuning a single stochastic test."""

    test_key: str
    variance: float
    observed_range: tuple[float, float]
    n_tune_samples: int
    tuned_at: str
    confidence: float = DEFAULT_TUNE_CONFIDENCE
    method: str = "maurer_pontil"
    #: Bounds declared by the test when it was tuned (the UCB depends on
    #: them; a later change of bounds marks the entry as stale).
    bounds: tuple[float, float] | None = None
    #: The collected test this profile belongs to (its pytest node id).
    #: Profiles without one are stored but never applied to a test.
    variant: str | None = None


def compute_variance_ucb(
    samples: np.ndarray,
    confidence: float = DEFAULT_TUNE_CONFIDENCE,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, str]:
    """Compute a one-sided upper confidence bound on the true variance.

    Returns ``(var_upper, method)`` with
    ``P(var_true <= var_upper) >= 1 - confidence``.

    When *bounds* are declared the UCB is distribution-free, via the
    self-bounding variance concentration of Maurer & Pontil (2009, Thm 10):
    with probability at least 1 - confidence,

        sqrt(Var) <= sqrt(V_n) + (b - a) * sqrt(2 ln(1/confidence) / (n - 1)).

    Without bounds we fall back to the chi-squared interval
    ``var_upper = (n - 1) V_n / chi2_quantile(confidence, n - 1)``, which is
    exact only for Gaussian data — a documented approximation, tagged
    ``method="chi2_gaussian_approx"`` in the result.  (In practice the
    tuned variance is consumed by ``bernstein_tuned``, which requires
    declared bounds, so the rigorous branch is the one that matters.)
    """
    n = len(samples)
    if n < 2:
        return float("inf"), "insufficient_samples"

    sample_var = float(np.var(samples, ddof=1))

    if bounds is not None:
        a, b = float(bounds[0]), float(bounds[1])
        slack = (b - a) * math.sqrt(2 * math.log(1 / confidence) / (n - 1))
        return (math.sqrt(sample_var) + slack) ** 2, "maurer_pontil"

    # Lower quantile of chi-squared: smaller quantile → larger UCB
    chi2_quantile = sp_stats.chi2.ppf(confidence, df=n - 1)
    if chi2_quantile <= 0:
        return float("inf"), "chi2_gaussian_approx"

    return (n - 1) * sample_var / chi2_quantile, "chi2_gaussian_approx"


def run_tune(
    func: object,
    n_tune: int,
    seed: int | None = None,
) -> tuple[np.ndarray, int]:
    """Run a test function n_tune times and collect samples.

    Returns (samples_array, seed_used).
    """
    rng, actual_seed = make_rng(seed)
    call = bind_sampler(func, rng)

    samples = np.empty(n_tune, dtype=np.float64)
    for i in range(n_tune):
        samples[i] = to_scalar(call(), i, n_tune)

    return samples, actual_seed


def tune_test(
    func: object,
    test_key: str,
    n_tune: int = 50_000,
    confidence: float = DEFAULT_TUNE_CONFIDENCE,
    seed: int | None = None,
    bounds: tuple[float, float] | None = None,
    variant: str | None = None,
) -> TuneResult:
    """Run the tuning procedure for a single test.

    Collects n_tune samples, computes a variance UCB, and returns a
    TuneResult.  When the test declares *bounds*, the UCB is distribution-free
    (Maurer-Pontil); otherwise a chi-squared (Gaussian-approximation) interval
    is used.

    Note on budgets: a test that later relies on the tuned variance fails
    spuriously either when its own concentration bound fails (probability
    <= failure_prob) or when the UCB missed the true variance (probability
    <= confidence), so its total flakiness is at most
    ``failure_prob + confidence``.
    """
    samples, _ = run_tune(func, n_tune, seed=seed)
    # A distribution-free UCB is only as good as the declared range.
    enforce_bounds(samples, bounds)

    variance_ucb, method = compute_variance_ucb(samples, confidence=confidence, bounds=bounds)
    observed_min = float(np.min(samples))
    observed_max = float(np.max(samples))

    return TuneResult(
        test_key=test_key,
        variance=variance_ucb,
        observed_range=(observed_min, observed_max),
        n_tune_samples=n_tune,
        tuned_at=datetime.now(UTC).isoformat(),
        confidence=confidence,
        method=method,
        bounds=None if bounds is None else (float(bounds[0]), float(bounds[1])),
        variant=variant,
    )


# ---------------------------------------------------------------------------
# .stochastic.toml persistence
# ---------------------------------------------------------------------------

_TOML_FILENAME = ".stochastic.toml"

# Project root pinned by the pytest plugin (pytest_configure) so that load
# and save resolve the same file regardless of the process cwd.
_project_root: Path | None = None


def set_project_root(root: Path | None) -> None:
    """Pin the directory used to resolve .stochastic.toml (None resets to cwd)."""
    global _project_root
    _project_root = root


def _toml_path(root: Path | None = None) -> Path:
    """Return the path to .stochastic.toml."""
    if root is None:
        root = _project_root if _project_root is not None else Path.cwd()
    return root / _TOML_FILENAME


def load_tuned_params(root: Path | None = None) -> dict[str, dict[str, object]]:
    """Load tuned parameters from .stochastic.toml.

    Returns a dict mapping test keys (``{module}.{qualname}`` of the test
    function) to their tuned parameter dicts.  Each entry has: variance,
    observed_range, tuned_at, n_tune_samples, confidence, method, bounds and
    ``variants``, a table mapping the node id of every profiled test to its
    variance bound.
    """
    path = _toml_path(root)
    if not path.exists():
        return {}

    with open(path, "rb") as f:
        data = tomllib.load(f)

    tests = data.get("tests", {})
    result: dict[str, dict[str, object]] = {}
    for key, params in tests.items():
        result[key] = dict(params)
    return result


def _merge_result(entry: dict[str, Any] | None, result: TuneResult) -> dict[str, object]:
    """Fold one tune result into the stored *entry* for its test function.

    Profiles of other variants of the same function are kept as long as they
    were made under the same declarations (method, bounds, confidence);
    otherwise the entry starts afresh.
    """
    bounds = None if result.bounds is None else list(result.bounds)
    compatible = (
        entry is not None
        and entry.get("method") == result.method
        and entry.get("bounds") == bounds
        and entry.get("confidence") == result.confidence
    )
    variants: dict[str, float] = {}
    observed_range = list(result.observed_range)
    if entry is not None and compatible and result.variant is not None:
        stored = entry.get("variants")
        if isinstance(stored, dict):
            variants = {str(k): float(v) for k, v in stored.items()}
            stored_range = entry.get("observed_range")
            if isinstance(stored_range, list) and len(stored_range) == 2:
                observed_range = [
                    min(float(stored_range[0]), observed_range[0]),
                    max(float(stored_range[1]), observed_range[1]),
                ]
    if result.variant is not None:
        variants[result.variant] = result.variance

    merged: dict[str, object] = {
        # The largest bound over the profiled variants (informational: a
        # test run looks up the variants it actually collects).
        "variance": max(variants.values()) if variants else result.variance,
        "observed_range": observed_range,
        "tuned_at": result.tuned_at,
        "n_tune_samples": result.n_tune_samples,
        "confidence": result.confidence,
        "method": result.method,
    }
    if bounds is not None:
        merged["bounds"] = bounds
    if variants:
        merged["variants"] = variants
    return merged


def save_tuned_params(
    results: list[TuneResult],
    root: Path | None = None,
) -> Path:
    """Write tuned parameters to .stochastic.toml.

    Merges with existing data: entries for other test functions are
    preserved, and so are the profiles of variants of a function that were
    not re-tuned (provided its declarations did not change).
    """
    path = _toml_path(root)

    # Load existing data
    existing = load_tuned_params(root)

    # Merge results
    for r in results:
        existing[r.test_key] = _merge_result(existing.get(r.test_key), r)

    # Write TOML manually (stdlib tomllib is read-only)
    lines = ["# Auto-generated by pytest-stochastic --stochastic-tune", ""]

    for test_key, params in sorted(existing.items()):
        header = f"tests.{_toml_string(test_key)}"
        lines.append(f"[{header}]")
        tables = {k: v for k, v in params.items() if isinstance(v, dict)}
        for k, v in sorted(params.items()):
            if k not in tables:
                lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")
        for name, table in sorted(tables.items()):
            lines.append(f"[{header}.{_toml_string(name)}]")
            for k, v in sorted(table.items()):
                lines.append(f"{_toml_string(str(k))} = {_toml_value(v)}")
            lines.append("")

    # Write-then-rename so a crash (or a concurrent reader) never sees a
    # half-written file.
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def _toml_string(text: str) -> str:
    """Format *text* as a TOML basic string (usable as a key or a value)."""
    out = ['"']
    for ch in text:
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif ch < " " or ch == "\x7f":
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _toml_value(v: object) -> str:
    """Format a Python value as a TOML literal."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if math.isnan(v):
            return "nan"
        return repr(v)
    if isinstance(v, str):
        return _toml_string(v)
    if isinstance(v, (list, tuple)):
        items = ", ".join(_toml_value(x) for x in v)
        return f"[{items}]"
    return repr(v)
