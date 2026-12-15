"""Prototype runner: batched / parallel / cached replicates, several claims per replicate.

One loop, three pluggable pieces:

* a **source** produces replicate values *in index order*, however it
  computes them: one at a time (``SerialSource``), K at a time as one array
  program (``BatchSource``), in a process pool (``PoolSource``), or from a
  cache (``CachedSource`` wraps any of them);
* a **schedule** says how many replicates the next round computes
  (``BatchSource`` only); it never sees anything the verdict depends on
  except the samples already consumed, and it cannot change the verdict;
* one ``SequentialTest`` per **claim**; a replicate is a vector with one
  statistic per claim.

Replicate i is computed from ``SeedSequence(seed, spawn_key=(i,))`` only
(``batched.replicate_rng``), and the stopping rule of every claim is applied
sample by sample in index order, so each claim's verdict and n are the
verdict and n of the plain serial test on the same stream -- whatever the
source, the batch sizes, the number of workers or the completion order.
Replicates computed beyond the stopping point are discarded unexamined
(including any error they raised), exactly as ``runtime.run_test`` does for
its internal batches.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from batched import replicate_rng, replicate_rngs

from pytest_stochastic.runtime import check_assertion, compute_estimate
from pytest_stochastic.selection import TestPlan
from pytest_stochastic.sequential import SequentialTest

# ---------------------------------------------------------------------------
# Sources: produce rows of statistics (shape (count, J)) in index order
# ---------------------------------------------------------------------------


class ReplicateError(Exception):
    """A replicate raised; carries its index."""

    def __init__(self, index: int, exc: BaseException):
        super().__init__(f"replicate {index} raised {exc!r}")
        self.index = index
        self.exc = exc


def _as_rows(values, count: int) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[0] != count:
        raise ValueError(f"batched function returned {a.shape[0]} rows for {count} replicates")
    return a


class SerialSource:
    """``f(rng) -> statistic or vector``, one replicate per call."""

    def __init__(self, f: Callable, seed: int):
        self.f, self.seed = f, seed
        self.computed = 0
        self.rounds = 0

    def next_chunk(self, start: int) -> tuple[np.ndarray, ReplicateError | None]:
        self.rounds += 1
        self.computed += 1
        try:
            v = self.f(replicate_rng(self.seed, start))
        except Exception as exc:  # deferred by the runner
            return np.empty((0, 0)), ReplicateError(start, exc)
        return _as_rows([np.atleast_1d(v)], 1), None

    def close(self, used: int) -> None:
        pass


class BatchSource:
    """``f(list_of_rngs) -> (K,) or (K, J) array``: K replicates per call.

    ``schedule(start, round_index) -> size`` sets the round sizes.  If a
    batched call raises, the round is recomputed one replicate at a time
    (``f([rng_i])``) to find the first replicate that fails; per-replicate
    seeding makes the recomputed values identical.
    """

    def __init__(self, f: Callable, seed: int, schedule: Callable[[int, int], int]):
        self.f, self.seed, self.schedule = f, seed, schedule
        self.computed = 0
        self.rounds = 0
        self.sizes: list[int] = []

    limit: int | None = None  # set by the runner: never compute past n_max

    def next_chunk(self, start: int):
        m = max(1, int(self.schedule(start, self.rounds)))
        if self.limit is not None:
            m = min(m, self.limit - start)
        self.rounds += 1
        self.sizes.append(m)
        self.computed += m
        try:
            return _as_rows(self.f(replicate_rngs(self.seed, start, m)), m), None
        except Exception:
            rows = []
            for i in range(start, start + m):
                try:
                    rows.append(_as_rows(self.f([replicate_rng(self.seed, i)]), 1)[0])
                except Exception as exc:
                    return (np.array(rows) if rows else np.empty((0, 0))), ReplicateError(i, exc)
            return np.array(rows), None  # pragma: no cover - flaky batch call

    def close(self, used: int) -> None:
        pass


def _pool_task(f: Callable, seed: int, i: int):
    try:
        return True, np.atleast_1d(np.asarray(f(replicate_rng(seed, i)), dtype=np.float64))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # incl. pytest.fail/skip outcomes: returned, not
        # raised, so the runner can defer it to its index (and ignore it if the
        # test stops before that index)
        try:
            import pickle

            pickle.dumps(exc)
        except Exception:
            exc = RuntimeError(repr(exc))
        return False, exc


class PoolSource:
    """``workers`` replicates in flight: the main process plus ``workers - 1``
    pool processes.  Results are consumed strictly in index order; a later
    replicate finishing first just waits in its future.
    """

    def __init__(
        self, f: Callable, seed: int, workers: int, executor: ProcessPoolExecutor | None = None
    ):
        self.f, self.seed, self.W = f, seed, workers
        self.own = executor is None
        self.ex = executor or ProcessPoolExecutor(max_workers=max(1, workers - 1))
        self.futures: dict[int, Future] = {}
        self.submitted_upto = 0  # next index to consider for submission
        self.computed = 0
        self.rounds = 0

    def _main_index(self, i: int) -> bool:
        return self.W == 1 or i % self.W == 0

    def _fill(self, start: int) -> None:
        self.submitted_upto = max(self.submitted_upto, start)
        while self.submitted_upto < start + self.W:
            i = self.submitted_upto
            if not self._main_index(i):
                self.futures[i] = self.ex.submit(_pool_task, self.f, self.seed, i)
            self.submitted_upto += 1

    def next_chunk(self, start: int):
        self._fill(start)
        rows: list[np.ndarray] = []
        i = start
        while True:
            if self._main_index(i):
                if rows:  # hand over what is ready before working on our own share
                    break
                ok, v = _pool_task(self.f, self.seed, i)
                self.computed += 1
            else:
                fut = self.futures.pop(i, None)
                if fut is None:
                    break
                if rows and not fut.done():
                    self.futures[i] = fut
                    break
                ok, v = fut.result()
                self.computed += 1
            if not ok:
                return (np.array(rows) if rows else np.empty((0, 0))), ReplicateError(i, v)
            rows.append(v)
            i += 1
        # The window is topped up only when the runner asks for more, i.e.
        # after it has examined these rows: nothing new is started once the
        # test has stopped.
        self.rounds += 1
        return np.array(rows), None

    def close(self, used: int) -> None:
        for fut in self.futures.values():
            if not fut.cancel():  # already running: it is wasted work
                self.computed += 1
        self.futures.clear()
        if self.own:
            self.ex.shutdown(wait=True, cancel_futures=True)


class CachedSource:
    """Serves replicates from ``cache[(fingerprint, seed, i)]``; computes and
    stores the misses through *inner* (any source)."""

    def __init__(self, inner, cache: dict, fingerprint: str, seed: int):
        self.inner, self.cache, self.fp, self.seed = inner, cache, fingerprint, seed
        self.hits = 0

    @property
    def computed(self):
        return self.inner.computed

    @property
    def rounds(self):
        return self.inner.rounds

    def next_chunk(self, start: int):
        rows = []
        i = start
        while (self.fp, self.seed, i) in self.cache:
            rows.append(self.cache[(self.fp, self.seed, i)])
            i += 1
        if rows:
            self.hits += len(rows)
            return np.array(rows), None
        got, err = self.inner.next_chunk(start)
        for k, row in enumerate(got):
            self.cache[(self.fp, self.seed, start + k)] = row
        return got, err

    def close(self, used: int) -> None:
        self.inner.close(used)


def fingerprint(*parts: object) -> str:
    """Cache key for 'the code under test': the caller decides what goes in
    (function source, a git tree hash of src/, library versions, ...)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------


@dataclass
class ClaimResult:
    name: str
    passed: bool
    n: int
    sequential: bool
    estimate: float


@dataclass
class RunResult:
    claims: list[ClaimResult]
    used: int  # replicates examined (max over claims)
    computed: int  # replicates computed (>= used; the rest is waste)
    rounds: int
    seconds: float
    error: BaseException | None = None
    extra: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.claims)

    @property
    def n(self) -> int:
        return self.used


def run_claims(
    source,
    plans: Sequence[TestPlan],
    names: Sequence[str] | None = None,
    stop_on_first_failure: bool = False,
) -> RunResult:
    """Feed replicate rows (column j = statistic of claim j) to one sequential
    test per claim, in index order, until every claim is decided."""
    t0 = time.perf_counter()
    J = len(plans)
    names = list(names or [f"claim{j}" for j in range(J)])
    tests = [SequentialTest(p.config, p.properties, p.alpha_seq, p.beta_seq) for p in plans]
    decided: list[ClaimResult | None] = [None] * J
    n_cap = max(p.n_max for p in plans)
    if hasattr(source, "limit"):
        source.limit = n_cap
    store: list[np.ndarray] = []  # kept only for the fixed-n fallback
    drawn = 0
    error = None
    while drawn < n_cap and any(d is None for d in decided):
        rows, err = source.next_chunk(drawn)
        count = len(rows)
        # Validate in order; the first invalid row (or the raising replicate)
        # ends the usable prefix, and the problem is held back until the
        # rows before it have been examined.
        valid = count
        if count:
            bad = ~np.isfinite(rows).all(axis=1)
            for j, p in enumerate(plans):
                if p.config.bounds is not None:
                    a, b = p.config.bounds
                    slack = 1e-12 * max(abs(a), abs(b), b - a)
                    bad |= (rows[:, j] < a - slack) | (rows[:, j] > b + slack)
                    rows[:, j] = np.clip(rows[:, j], a, b)
            if bad.any():
                valid = int(np.argmax(bad))
                err = ValueError(f"replicate {drawn + valid} violates a declared property")
        for j, test in enumerate(tests):
            if decided[j] is not None:
                continue
            take = min(valid, plans[j].n_max - drawn)
            if take <= 0:
                continue
            dec, used = test.update(rows[:take, j])
            if dec is not None:
                decided[j] = ClaimResult(names[j], dec == "pass", drawn + used, True, test.mean)
        store.append(rows[:valid])
        if any(d is not None and not d.passed for d in decided) and stop_on_first_failure:
            drawn += valid
            break
        if err is not None and any(d is None for d in decided):
            error = err
            drawn += valid
            break
        drawn += count
    source.close(drawn)
    if error is None:
        allrows = np.concatenate(store) if store else np.empty((0, J))
        for j, p in enumerate(plans):
            if decided[j] is None and len(allrows) >= p.n_max:
                est = compute_estimate(
                    allrows[: p.n_max, j], p.bound.estimator_type, p.fixed_config, p.properties
                )
                r = check_assertion(est, p.config, p.bound, p.n_max, 0)
                decided[j] = ClaimResult(names[j], r.passed, p.n_max, False, est)
    claims = [d for d in decided if d is not None]
    used = max((c.n for c in claims), default=drawn)
    return RunResult(claims, used, source.computed, source.rounds, time.perf_counter() - t0, error)


def run_single(source, plan: TestPlan) -> RunResult:
    return run_claims(source, [plan])


# ---------------------------------------------------------------------------
# Schedules for BatchSource
# ---------------------------------------------------------------------------


def fixed(K: int) -> Callable[[int, int], int]:
    return lambda start, r: K


def planned(first: int, K: int) -> Callable[[int, int], int]:
    """First round ``first`` (e.g. a planned one-round size), then K."""
    return lambda start, r: first if r == 0 else K


def auto_workers() -> int:
    """Workers for in-test parallelism that do not oversubscribe xdist."""
    xdist = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    return max(1, (os.cpu_count() or 1) // xdist)


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


__all__ = [
    "BatchSource",
    "CachedSource",
    "PoolSource",
    "SerialSource",
    "auto_workers",
    "ceil_div",
    "fingerprint",
    "fixed",
    "math",
    "planned",
    "run_claims",
    "run_single",
]
