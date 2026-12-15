"""Run statistics certified *inside* a run from noisy evaluations.

``CertifiedReaches`` -- Y = 1{some checkpoint's true accuracy >= theta}.
    At each of K checkpoints the model is fixed and fresh test points are iid
    0/1 outcomes with mean acc_k, so the package's betting e-process (bounds
    (0, 1)) tests ``acc_k <= theta`` (to certify a hit) and ``acc_k >= theta``
    (to certify a miss) at level delta / K each; evaluation of a checkpoint
    stops when either crosses or after ``n_cap`` points.  Reported interval:

        lo = 1{some checkpoint certified >= theta}
        up = 0 if every checkpoint was certified < theta, else 1

    P(lo > Y) <= sum_k P(certify above | acc_k < theta) <= delta and
    P(up < Y) <= delta (Ville + union bound over checkpoints), so the outer
    test runs with slack = delta.  The run stops at the first certified hit.

``PrequentialBlockReaches`` -- same for the *block-average* accuracy of the
    iterates, certified from the training minibatches themselves.  Point i of
    the training stream is scored by the weights before its step, so
    X_i - mu_i (mu_i = accuracy of those weights) is a martingale difference
    sequence.  For lam in [0, 1), X_i in [0, 1] and a predictable Xhat in
    [0, 1],

        exp(lam (X_i - mu_i) - psi_E(lam) (X_i - Xhat_{i-1})^2),
        psi_E(lam) = -log(1 - lam) - lam,

    has conditional expectation <= 1 (Fan et al. 2015, as used in Howard et
    al. 2021, Thm 4), so at the *end* of a block of n points
    M = exp(lam sum(X_i - theta) - psi_E(lam) V) <= that product whenever the
    block average of mu_i is <= theta, and Markov gives P(M >= 1/d) <= d.
    (The null "the average over the block is <= theta" is only checked at
    the block end: partial sums need not be below theta mid-block.)
"""

from __future__ import annotations

import math

import numpy as np
from core import RunStatistic

from pytest_stochastic.sequential import OneSidedEProcess

_BOUNDS = {"bounds": (0.0, 1.0)}


class CertifiedReaches(RunStatistic):
    def __init__(self, theta, n_checkpoints, delta, n_cap=2000, chunk=50, gap=0.03):
        self.theta, self.K, self.delta = theta, n_checkpoints, delta
        self.n_cap, self.chunk, self.gap = n_cap, chunk, gap
        self.thr = math.log(n_checkpoints / delta)
        self.seen = 0
        self.ambiguous = False
        self.lo, self.up = 0.0, 1.0
        self.points = 0

    def _evaluate(self, ev) -> str:
        above = OneSidedEProcess(self.theta, 1, self.gap, _BOUNDS)  # H: acc <= theta
        below = OneSidedEProcess(self.theta, -1, self.gap, _BOUNDS)  # H: acc >= theta
        n, s = 0, 0.0
        need_below = not self.ambiguous
        while n < self.n_cap:
            x = ev.correct(self.chunk)
            n += len(x)
            s += x.sum()
            self.extra_cost += len(x) * ev.point_cost
            self.points += len(x)
            if above.update(x).max() >= self.thr:
                return "above"
            if need_below and below.update(x).max() >= self.thr:
                return "below"
            # Abandoning is always allowed; once a miss can no longer be
            # certified for this run there is no reason to chase it.
            if not need_below and n >= 200 and s / n <= self.theta:
                return "unknown"
        return "unknown"

    def observe(self, obs):
        ev = obs.payload.get("eval") if isinstance(obs.payload, dict) else obs.payload
        if ev is None:
            return
        self.seen += 1
        verdict = self._evaluate(ev)
        if verdict == "above":
            self.lo = self.up = 1.0
            self.done = True
            return
        if verdict == "unknown":
            self.ambiguous = True
        if self.seen >= self.K:
            self.lo, self.up = 0.0, (1.0 if self.ambiguous else 0.0)
            self.done = True


LAMBDAS = np.geomspace(0.02, 0.9, 12)
PSI = -np.log1p(-LAMBDAS) - LAMBDAS


def eb_block_log_evalue(x: np.ndarray, theta: float) -> float:
    """log of the empirical-Bernstein mixture e-value for H: mean(mu_i) <= theta."""
    n = len(x)
    cum = np.cumsum(x)
    xhat_prev = np.empty(n)
    xhat_prev[0] = theta
    xhat_prev[1:] = (theta + cum[:-1]) / np.arange(2, n + 1)
    s = float(cum[-1] - n * theta)
    v = float(np.sum((x - xhat_prev) ** 2))
    logs = LAMBDAS * s - PSI * v
    peak = logs.max()
    return float(peak + math.log(np.mean(np.exp(logs - peak))))


class PrequentialBlockReaches(RunStatistic):
    """Y = 1{some aligned block of k steps has average iterate accuracy >= theta}."""

    def __init__(self, theta, block, horizon, delta):
        self.theta, self.k, self.T, self.delta = theta, block, horizon, delta
        self.n_blocks = horizon // block
        self.thr = math.log(self.n_blocks / delta)
        self.buf: list[np.ndarray] = []
        self.ambiguous = False
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        self.buf.append(obs.payload["preq"])
        if obs.step % self.k:
            return
        x = np.concatenate(self.buf)
        self.buf = []
        if eb_block_log_evalue(x, self.theta) >= self.thr:
            self.lo = self.up = 1.0
            self.done = True
            return
        if eb_block_log_evalue(1.0 - x, 1.0 - self.theta) < self.thr:
            self.ambiguous = True
        if obs.step >= self.n_blocks * self.k:
            self.lo, self.up = 0.0, (1.0 if self.ambiguous else 0.0)
            self.done = True
