"""pytest plugin entry point for pytest-stochastic.

Registers the plugin hooks so that functions decorated with
``@stochastic_test`` are collected and executed by pytest.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from .decorator import DISTRIBUTIONAL_TEST_MARKER, STOCHASTIC_TEST_MARKER, apply_tuned_variance
from .fingerprint import (
    FingerprintSession,
    configure_session,
    current_session,
    set_current_node_id,
)

# Accumulated tune results for the session (written at the end).
_tune_results: list[object] = []

_outer_fingerprint_session = pytest.StashKey[FingerprintSession | None]()


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``stochastic`` marker and pin tune-file resolution to rootdir."""
    config.addinivalue_line(
        "markers",
        "stochastic: test managed by pytest-stochastic (@stochastic_test or @distributional_test)",
    )

    # Resolve .stochastic.toml relative to the pytest rootdir rather than the
    # process cwd, and drop any parameters cached under a previous root.
    from .decorator import _reset_tuned_params_cache
    from .tune import set_project_root

    set_project_root(Path(config.rootpath))
    _reset_tuned_params_cache()

    # A pytest run inside a test (pytester) must not clobber the outer run's
    # fingerprint session, so remember it and restore it at unconfigure.
    config.stash[_outer_fingerprint_session] = current_session()
    configure_session(
        FingerprintSession(
            Path(config.rootpath),
            update=bool(config.getoption("stochastic_update_fingerprints", default=False)),
        )
    )


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the fingerprint session of any enclosing pytest run."""
    configure_session(config.stash.get(_outer_fingerprint_session, None))


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--stochastic-*`` CLI options."""
    group = parser.getgroup("stochastic", "Stochastic testing options")
    group.addoption(
        "--stochastic-tune",
        action="store_true",
        default=False,
        help="Run in tuning mode: profile stochastic tests and write "
        "discovered parameters to .stochastic.toml",
    )
    group.addoption(
        "--stochastic-tune-samples",
        type=int,
        default=50_000,
        help="Number of samples to collect per test during tuning (default: 50000)",
    )
    group.addoption(
        "--stochastic-update-fingerprints",
        action="store_true",
        default=False,
        help="Run fingerprinted tests in full and store the fingerprints of those "
        "that pass in .stochastic-fingerprints.json",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> object:
    """Tell fingerprinted tests which test they are running as."""
    set_current_node_id(item.nodeid)
    try:
        yield
    finally:
        set_current_node_id(None)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> None:
    """In tune mode, replace normal execution with tuning."""
    if not item.config.getoption("stochastic_tune", default=False):
        return

    if not isinstance(item, pytest.Function):
        return

    obj = item.obj
    if not hasattr(obj, STOCHASTIC_TEST_MARKER):
        return

    from .tune import tune_test

    # The decorator attaches the undecorated test function so tune mode can
    # profile it directly.
    original_fn = getattr(obj, "_stochastic_original", None)
    if original_fn is None:
        return

    n_tune = item.config.getoption("stochastic_tune_samples", default=50_000)
    # Entries are keyed by the function (module + qualname); within an entry
    # every collected test -- each parametrization, fixture parameter or
    # inheriting class -- is profiled under its own node id.
    test_key = f"{original_fn.__module__}.{original_fn.__qualname__}"
    config = getattr(obj, STOCHASTIC_TEST_MARKER)
    # Profile the function exactly as the test would call it: bound to its
    # instance (for test methods) and with the fixtures pytest resolved.
    instance = getattr(obj, "__self__", None)
    bound_fn = original_fn if instance is None else original_fn.__get__(instance)
    fixtures = {
        name: item.funcargs[name]
        for name in inspect.signature(obj).parameters
        if name in item.funcargs
    }
    sampler = functools.partial(bound_fn, **fixtures)
    result = tune_test(sampler, test_key, n_tune=n_tune, bounds=config.bounds, variant=item.nodeid)
    _tune_results.append(result)

    # Report the result
    reporter = item.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"  TUNED {item.nodeid}: variance_ucb={result.variance:.6g}, "
            f"range=[{result.observed_range[0]:.6g}, {result.observed_range[1]:.6g}], "
            f"n={result.n_tune_samples}"
        )

    # Raising Skipped prevents the wrapped test body from also running.
    pytest.skip("Tuning completed (skipping normal test execution)")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write fingerprints and tune results at session end."""
    fingerprints = current_session()
    if fingerprints is not None:
        count = len(fingerprints.pending)
        path = fingerprints.flush()
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if path is not None and reporter is not None:
            reporter.write_line(f"\nFingerprints of {count} test(s) written to {path}")

    if not _tune_results:
        return

    from .tune import TuneResult, save_tuned_params

    results = [r for r in _tune_results if isinstance(r, TuneResult)]
    if not results:
        return

    root = Path(session.config.rootpath)
    path = save_tuned_params(results, root=root)

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter:
        reporter.write_line(f"\nTuned parameters written to {path}")

    # Clear for next session (relevant in test scenarios)
    _tune_results.clear()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tag stochastic tests and settle which of them may use a tuned variance.

    Stochastic and distributional tests receive the ``stochastic`` marker.
    Each ``@stochastic_test`` function is then told which tests it was
    collected as, so that a tuned variance is applied only when every one of
    them has been profiled (see :func:`~.decorator.apply_tuned_variance`).
    """
    collected: dict[int, tuple[object, list[str]]] = {}
    for item in items:
        if not isinstance(item, pytest.Function):
            continue
        obj = item.obj
        if hasattr(obj, STOCHASTIC_TEST_MARKER) or hasattr(obj, DISTRIBUTIONAL_TEST_MARKER):
            item.add_marker(pytest.mark.stochastic)
        function = getattr(obj, "__func__", obj)  # unwrap bound methods
        if hasattr(function, "_stochastic_base_plan"):
            collected.setdefault(id(function), (function, []))[1].append(item.nodeid)

    if config.getoption("stochastic_tune", default=False):
        return  # profiling: the tests themselves do not run
    for function, variants in collected.values():
        apply_tuned_variance(function, variants)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
    call: pytest.CallInfo[None],
) -> object:
    """Append stochastic test details to verbose output."""
    outcome = yield
    report = outcome.get_result()

    if call.when != "call" or report is None:
        return

    if not isinstance(item, pytest.Function):
        return

    obj = item.obj
    result = getattr(obj, "_stochastic_result", None)
    dist_result = getattr(obj, "_distributional_result", None)
    if result is None and dist_result is None:
        return

    if result is not None:
        # Concise summary: [method, n=..., observed=...]
        detail = f" {result.detail}"
        failure_message = result.message
    elif dist_result is not None:
        detail = f" {dist_result['detail']}"
        failure_message = f"Distributional test FAILED {dist_result['detail']}"
    else:  # pragma: no cover - unreachable, guarded above
        return

    # Attach the detail to the report sections so it appears in verbose output.
    # Using a "stochastic" section makes it available to terminal writers.
    report.sections.append(("stochastic", detail))

    # Also extend the longrepr for failures so details are visible in tracebacks.
    if report.failed and report.longrepr:
        report.sections.append(("Stochastic Test Details", failure_message))

    # In verbose mode, modify the status word to include stochastic details.
    if item.config.option.verbose >= 1 and (report.passed or report.failed):
        report._stochastic_detail = detail


def pytest_report_teststatus(
    report: pytest.TestReport,
    config: pytest.Config,
) -> tuple[str, str, str] | None:
    """Customize the verbose status line for stochastic tests."""
    if report.when != "call":
        return None

    detail = getattr(report, "_stochastic_detail", None)
    if detail is None:
        return None

    if report.passed:
        return "passed", ".", f"PASSED{detail}"
    if report.failed:
        return "failed", "F", f"FAILED{detail}"
    return None


@pytest.fixture
def stochastic_rng(request: pytest.FixtureRequest) -> np.random.Generator:
    """Provide a seeded numpy RNG as a pytest fixture.

    The seed is a stable digest of the test node id, so the same test always
    gets the same stream — across processes and runs (unlike the builtin
    ``hash``, which is salted per process).
    """
    digest = hashlib.sha256(request.node.nodeid.encode()).digest()
    seed = int.from_bytes(digest[:4], "little")
    return np.random.default_rng(seed)
