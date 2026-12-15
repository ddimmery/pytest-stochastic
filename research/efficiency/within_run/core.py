"""Within-run evidence: interval-valued run statistics and runs that stop early.

The outer test (between runs) is the package's betting / Catoni e-process,
unchanged except for one thing: each run reports an *interval*
``[lo, up]`` for its run-level statistic ``Y`` instead of the value itself.
Every one-sided e-process is fed the end of the interval least favourable
to rejecting its null:

* a process for ``H: mean <= m`` (sign +1, large values are evidence) gets ``lo``,
* a process for ``H: mean >= m`` (sign -1) gets ``up``.

Validity (``lemma``).  Every per-sample factor ``exp g(y)`` of the package
is non-decreasing in the oriented value ``y = sign * (x - m)``.  If
``lo <= Y`` surely, then ``exp g(lo - m) <= exp g(Y - m)`` pointwise, so
``E[exp g(lo - m) | past] <= E[exp g(Y - m) | past] <= 1`` under
``H: E[Y] <= m``: the substituted process is dominated by a test
supermartingale and Ville's inequality applies unchanged.  If the interval
is only *probably* right, ``P(Y not in [lo, up]) <= delta``, and the data
are bounded in ``[a, b]``, then ``E[lo] <= E[Y] + delta (b - a)``, so the
betting factor ``1 + lam (lo - m')`` (linear in ``lo``) is a valid factor
for ``H: E[Y] <= m`` once the null is shifted to ``m' = m + delta (b - a)``
(and mirror for ``up``).  The shift is the ``slack`` argument.  (For
non-linear factors use a union bound over runs instead, see NOTES.md.)

The run may be stopped at *any* time, by any rule -- including one that
looks at the outer test's state -- because the interval it reports is a
fixed function of the run's own randomness once the rule is fixed, and the
rule for run ``i`` is fixed given runs ``1..i-1``.  Stopping a run early
only widens its interval.

Runs are generators that yield per-step observations; a ``RunStatistic``
consumes them, reports the current interval and says when it is final.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])  # research/efficiency

from pytest_stochastic.selection import build_plan
from pytest_stochastic.sequential import (
    OneSidedEProcess,
    bad_regions,
    ok_nulls,
    passes_tolerance_rule,
)
from pytest_stochastic.validation import validate_and_build_config

_MARGIN = 1e-9


def plan_for(claim: dict, **extra):
    c = dict(claim)
    c.update(extra)
    config = validate_and_build_config(
        expected=c["expected"],
        atol=c["atol"],
        rtol=0.0,
        failure_prob=c["failure_prob"],
        miss_prob=c["miss_prob"],
        bounds=c.get("bounds"),
        variance=c.get("variance"),
        sub_gaussian_param=None,
        symmetric=False,
        moment_bound=None,
        side=c["side"],
    )
    return build_plan(config, dict(config.declared_properties))


# ---------------------------------------------------------------------------
# The outer test on interval-valued observations
# ---------------------------------------------------------------------------


class IntervalSequentialTest:
    """``SequentialTest`` for runs that report ``lo <= Y <= up``.

    ``slack`` is ``delta * (b - a)`` when the intervals hold only with
    probability ``1 - delta`` each (betting factors only); 0 when they are sure.
    With ``lo == up`` and ``slack == 0`` this is exactly the package's test.
    """

    def __init__(self, config, properties, alpha, beta, slack=0.0):
        if slack > 0 and set(properties) - {"bounds"}:
            raise ValueError("slack > 0 is only valid for the (linear) betting factor")
        self.config = config
        mu0, tol = config.expected, config.tol
        self._pass, self._fail = [], []
        for (bad, sign), (ok, ok_sign) in zip(bad_regions(config), ok_nulls(config), strict=True):
            self._pass.append(
                [
                    OneSidedEProcess(
                        bad + sign * slack, sign, max(abs(mu0 - bad), tol), properties
                    ),
                    sign,
                ]
            )
            far = mu0 - sign * 2.0 * tol
            self._fail.append(
                OneSidedEProcess(
                    ok + ok_sign * slack, ok_sign, max(abs(far - ok), tol), properties
                )
            )
        self._fail_offset = math.log(len(self._fail))
        self._fail_thr = math.log(1.0 / alpha) + _MARGIN
        self._pass_thr = math.log(1.0 / beta) + _MARGIN
        self._passed_regions = [False] * len(self._pass)
        self._ok_rejected = False
        self.n = 0
        self.sum_lo = 0.0
        self.sum_up = 0.0

    @staticmethod
    def _feed(proc: OneSidedEProcess, lo: float, up: float) -> float:
        return float(proc.update(np.array([lo if proc.sign == 1 else up]))[0])

    def update(self, lo: float, up: float) -> str | None:
        assert lo <= up + 1e-15
        self.n += 1
        self.sum_lo += lo
        self.sum_up += up
        m_lo, m_up = self.sum_lo / self.n, self.sum_up / self.n
        if not self._ok_rejected:
            logs = [self._feed(p, lo, up) for p in self._fail]
            log_e = logs[0] if len(logs) == 1 else float(np.logaddexp(*logs))
            self._ok_rejected = log_e - self._fail_offset >= self._fail_thr
        for i, (proc, _sign) in enumerate(self._pass):
            if not self._passed_regions[i]:
                self._passed_regions[i] = self._feed(proc, lo, up) >= self._pass_thr
        rule_pass = bool(passes_tolerance_rule(m_lo, self.config)) and bool(
            passes_tolerance_rule(m_up, self.config)
        )
        cfg = self.config
        lo_thr, hi_thr = cfg.expected - cfg.tol, cfg.expected + cfg.tol
        if cfg.side == "greater":
            rule_fail = m_up <= lo_thr
        elif cfg.side == "less":
            rule_fail = m_lo >= hi_thr
        else:
            rule_fail = m_up <= lo_thr or m_lo >= hi_thr
        if all(self._passed_regions) and rule_pass:
            return "pass"
        if self._ok_rejected and rule_fail:
            return "fail"
        return None

    def cap_decision(self) -> str:
        """Undecided at n_max: the tolerance rule on the midpoint (prototype only)."""
        mid = 0.5 * (self.sum_lo + self.sum_up) / max(self.n, 1)
        return "pass" if passes_tolerance_rule(mid, self.config) else "fail"


# ---------------------------------------------------------------------------
# Run statistics (consume per-step observations, report an interval)
# ---------------------------------------------------------------------------


@dataclass
class Obs:
    """One observation yielded by a run."""

    step: int
    cost: float  # procedure steps spent since the previous observation
    value: float | None = None  # exact metric of the current iterate (if known)
    payload: object = None  # anything else (an evaluator, a prequential batch, ...)


class RunStatistic:
    lo: float
    up: float
    done: bool = False
    extra_cost: float = 0.0  # evaluation cost spent by the statistic itself

    def observe(self, obs: Obs) -> None:
        raise NotImplementedError

    def finish(self) -> None:
        """The run ended (horizon reached or stopped): fix the final interval."""


class Final(RunStatistic):
    """Y = metric at the horizon (the baseline; never stops early)."""

    def __init__(self, horizon: int, a: float = 0.0, b: float = 1.0):
        self.T, self.lo, self.up = horizon, a, b
        self.last = None

    def observe(self, obs):
        self.last = obs.value
        if obs.step >= self.T:
            self.lo = self.up = obs.value
            self.done = True


class Reaches(RunStatistic):
    """Y = 1{metric <= eps (or >= eps if ``above``) at some step <= T}.

    Exact when the metric is observed exactly (known solution); the run
    stops at the first hit, where Y = 1 is determined.
    """

    def __init__(self, eps: float, horizon: int, above: bool = False):
        self.eps, self.T, self.above = eps, horizon, above
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        v = obs.value
        if (v >= self.eps) if self.above else (v <= self.eps):
            self.lo = self.up = 1.0
            self.done = True
        elif obs.step >= self.T:
            self.lo = self.up = 0.0
            self.done = True


class ReachesAndStays(RunStatistic):
    """Y = 1{for some t, metric_t <= eps and metric_s <= eps_stay for s in (t, t+W]}, t+W <= T.

    Guards the "reaches" claim against runs that touch the target and then
    drift away; still exact for an exactly observed metric.  The run stops
    once a stay of W steps is complete (cost tau + W).
    """

    def __init__(self, eps: float, eps_stay: float, window: int, horizon: int):
        self.eps, self.eps_stay, self.W, self.T = eps, eps_stay, window, horizon
        self.entered: int | None = None
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        v = obs.value
        if self.entered is not None and v > self.eps_stay:
            self.entered = None
        if self.entered is None and v <= self.eps and obs.step + self.W <= self.T:
            self.entered = obs.step
        if self.entered is not None and obs.step - self.entered >= self.W:
            self.lo = self.up = 1.0
            self.done = True
        elif obs.step >= self.T or (self.entered is None and obs.step + self.W > self.T):
            self.lo = self.up = 0.0
            self.done = True


class HittingTime(RunStatistic):
    """Y = min(tau_eps, T) / T in [0, 1]; the run stops at tau_eps."""

    def __init__(self, eps: float, horizon: int):
        self.eps, self.T = eps, horizon
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        if obs.value <= self.eps or obs.step >= self.T:
            self.lo = self.up = min(obs.step, self.T) / self.T
            self.done = True


class BestClipped(RunStatistic):
    """Y = min_{t <= T} metric_t (best iterate).  Stop once the running min <= c.

    Stopped early: Y in [a, running min].  Run to T: Y exact.
    """

    def __init__(self, c: float, horizon: int, a: float = 0.0):
        self.c, self.T, self.a = c, horizon, a
        self.best = math.inf
        self.lo, self.up = a, math.inf

    def observe(self, obs):
        self.best = min(self.best, obs.value)
        if self.best <= self.c:
            self.lo, self.up = self.a, self.best
            self.done = True
        elif obs.step >= self.T:
            self.lo = self.up = self.best
            self.done = True


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


@dataclass
class OuterResult:
    decision: str
    runs: int
    steps: float
    capped: bool = False
    eval_steps: float = 0.0


def run_outer(
    make_run: Callable[[np.random.Generator], Iterator[Obs]],
    make_stat: Callable[[], RunStatistic],
    test: IntervalSequentialTest,
    rng: np.random.Generator,
    n_max: int,
) -> OuterResult:
    steps = 0.0
    eval_steps = 0.0
    for i in range(n_max):
        run = make_run(rng)
        stat = make_stat()
        for obs in run:
            steps += obs.cost
            stat.observe(obs)
            if stat.done:
                break
        run.close()
        stat.finish()
        steps += stat.extra_cost
        eval_steps += stat.extra_cost
        d = test.update(stat.lo, stat.up)
        if d is not None:
            return OuterResult(d, i + 1, steps, eval_steps=eval_steps)
    return OuterResult(test.cap_decision(), n_max, steps, capped=True, eval_steps=eval_steps)
