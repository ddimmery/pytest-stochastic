"""Anytime-valid tests on control-variate-adjusted statistics.

Setting
-------
Replicate ``i`` produces the statistic ``X_i`` in the declared ``[a, b]`` and
auxiliary statistics ``Z_i`` (a vector) in a declared box ``[zlo, zhi]``,
whose mean ``zeta`` is known up to ``+-eps`` (``eps = 0`` for an exact mean).
``Z_i`` must be a function of the replicate's *random inputs* only, so its
law does not depend on the code under test.

The adjusted statistic is

    Y_i = X_i - c_i . (Z_i - zeta)

with ``c_i`` *predictable*: a function of replicates ``1..i-1`` only.  Then

    E[Y_i | F_{i-1}] = mu - c_i . (E Z - zeta)   in   [mu - |c_i|.eps, mu + |c_i|.eps]

and ``Y_i`` lies in the predictable interval

    [a - max_box c_i.(z - zeta),  b - min_box c_i.(z - zeta)].

Betting factor
--------------
To test ``H: mu <= m`` (``sign=+1``; ``sign=-1`` mirrors it) the factor is

    1 + lam_i * (Y_i - m_i),   m_i = m + |c_i| . eps,
    lam_i = min(lam, 1 / (m_i - y_lo_i))    (the predictable cap)

for each ``lam`` of a fixed grid (the framework's own ``_betting_family``
grid for the range of ``X``).  Under ``H`` and the event that ``zeta`` is
within ``eps`` of ``E Z``:

    E[1 + lam_i (Y_i - m_i) | F_{i-1}] = 1 + lam_i (E[Y_i | F_{i-1}] - m_i) <= 1

because ``lam_i >= 0`` is ``F_{i-1}``-measurable and
``E[Y_i | F_{i-1}] <= mu + |c_i|.eps <= m_i``; and the factor is >= 0
because ``lam_i <= 1 / (m_i - y_lo_i)``.  So each component is a test
supermartingale, and so is any fixed mixture of components (including
components with ``c = 0``, i.e. the plain test).  The event about ``zeta``
fails with probability at most ``delta_zeta``, charged to the error budget
by a union bound.

This is exactly a two-dimensional bet ``1 + lam (X - m) - lam c.(Z - zeta)``
on ``X`` and on the known-mean side information: the best such bet grows at
least as fast as the best bet on ``X`` alone (take ``c = 0``).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from pytest_stochastic.sequential import (
    _betting_family,
    bad_regions,
    ok_nulls,
    passes_tolerance_rule,
)
from pytest_stochastic.types import TestConfig


class PredictableBetting:
    """Mixture betting e-process for ``H: mu <= m`` (sign=+1) / ``mu >= m`` (-1).

    ``update(y, lo, hi, shift)`` consumes one adjusted sample ``y`` known in
    advance to lie in ``[lo, hi]`` and whose conditional mean may exceed
    ``mu`` by at most ``shift`` (``|c_i| . eps``).
    """

    def __init__(self, m, sign, gap, a, b, variance=None, grid_m=None):
        # ``grid_m`` (default ``m``) fixes the bet grid independently of the
        # null actually tested, so that the process is monotone in ``m``.
        self.m, self.sign = float(m), sign
        gm = self.m if grid_m is None else float(grid_m)
        y_min, y_max = (a - gm, b - gm) if sign == 1 else (gm - b, gm - a)
        if y_min >= 0 or y_max <= 0:
            raise ValueError("null at the edge of the support: not handled here")
        fam = _betting_family(y_min, y_max, gap, variance)
        self.lams = fam.lambdas
        self.logw = fam.log_weights
        self.logW = np.zeros(len(self.lams))

    def log_factors(self, y, lo, hi, shift=0.0):
        """Per-component log factors for one sample (does not update)."""
        m = self.m + self.sign * shift  # move the null against us
        u = self.sign * (y - m)
        u_min = (lo - m) if self.sign == 1 else (m - hi)
        if u_min >= 0:
            # every admissible y is >= m: the null forces y == m a.s.
            return np.full(len(self.lams), np.inf if u > 0 else 0.0)
        lam = np.minimum(self.lams, 1.0 / (-u_min))
        with np.errstate(divide="ignore"):
            return np.log1p(np.maximum(lam * u, -1.0))

    def update(self, y, lo, hi, shift=0.0):
        self.logW += self.log_factors(y, lo, hi, shift)
        return self.value

    @property
    def value(self):
        a = self.logW + self.logw
        top = np.max(a)
        if not np.isfinite(top):
            return top
        return float(top + np.log(np.sum(np.exp(a - top))))


def box_extremes(c, zlo, zhi, zeta):
    """min and max of c.(z - zeta) over the box zlo <= z <= zhi."""
    lo_terms = c * (zlo - zeta)
    hi_terms = c * (zhi - zeta)
    return float(np.sum(np.minimum(lo_terms, hi_terms))), float(
        np.sum(np.maximum(lo_terms, hi_terms))
    )


@dataclass
class CVSpec:
    zeta: np.ndarray  # declared means
    eps: np.ndarray  # half-width of the uncertainty about each mean
    zlo: np.ndarray
    zhi: np.ndarray
    delta: float = 0.0  # P(some mean outside zeta +- eps), charged to both budgets
    ridge: float = 1e-9
    warmup: int = 5  # use c = 0 until this many replicates are seen (plus dim)
    c_max: float | None = None  # optional clip on |c_k|


class PredictableCoefficient:
    """c_i = least-squares slope of X on (Z - zeta), fitted on replicates < i."""

    def __init__(self, spec: CVSpec):
        self.spec = spec
        k = len(spec.zeta)
        self.k = k
        self.n = 0
        self.sx = 0.0
        self.sz = np.zeros(k)
        self.szz = np.zeros((k, k))
        self.szx = np.zeros(k)
        self.sxx = 0.0

    def current(self):
        if self.n < self.spec.warmup + self.k:
            return np.zeros(self.k)
        n = self.n
        zbar = self.sz / n
        xbar = self.sx / n
        # covariance of Z around its *known* mean, cross-covariance around means
        czz = self.szz / n - np.outer(zbar, zbar)
        czx = self.szx / n - zbar * xbar
        scale = np.trace(czz) / self.k + 1e-300
        c = np.linalg.solve(czz + self.spec.ridge * scale * np.eye(self.k), czx)
        if self.spec.c_max is not None:
            c = np.clip(c, -self.spec.c_max, self.spec.c_max)
        return c

    def observe(self, x, z):
        zc = z - self.spec.zeta
        self.n += 1
        self.sx += x
        self.sz += zc
        self.szz += np.outer(zc, zc)
        self.szx += zc * x


class CVSequentialTest:
    """The framework's decision rule (sequential.SequentialTest) on Y_i.

    ``mixture`` chooses the e-processes: ``"plain"`` (c = 0 throughout; this
    reproduces the framework's betting test), ``"cv"`` (predictable c),
    ``"both"`` (equal-weight average of the two, an e-process as well),
    ``"shrink"`` (equal-weight average over c in {0, c/4, c/2, c}: lets the
    mixture trade residual variance against the wider range of Y), or an
    explicit tuple of shrink factors.
    """

    def __init__(self, config: TestConfig, alpha, beta, spec: CVSpec | None, mixture="both"):
        if spec is None:
            mixture = "plain"
        self.config, self.spec, self.mixture = config, spec, mixture
        a, b = (float(v) for v in config.bounds)
        self.a, self.b = a, b
        delta = spec.delta if spec is not None else 0.0
        self.log_fail = math.log(1.0 / (alpha - delta))
        self.log_pass = math.log(1.0 / (beta - delta))
        mu0, tol = config.expected, config.tol
        named = {
            "plain": (0.0,),
            "cv": (1.0,),
            "both": (0.0, 1.0),
            "shrink": (0.0, 0.25, 0.5, 1.0),
        }
        kinds = tuple(named[mixture]) if isinstance(mixture, str) else tuple(mixture)
        self.kinds = kinds
        self.pass_procs, self.fail_procs = [], []
        for (bad, sign), (ok, ok_sign) in zip(bad_regions(config), ok_nulls(config), strict=True):
            self.pass_procs.append(
                {k: PredictableBetting(bad, sign, max(abs(mu0 - bad), tol), a, b) for k in kinds}
            )
            far = mu0 - sign * 2.0 * tol
            self.fail_procs.append(
                {k: PredictableBetting(ok, ok_sign, max(abs(far - ok), tol), a, b) for k in kinds}
            )
        self.fail_offset = math.log(len(self.fail_procs))
        self.coef = PredictableCoefficient(spec) if spec is not None else None
        self.pass_done = [False] * len(self.pass_procs)
        self.ok_rejected = False
        self.n = 0
        self.sum_y = {k: 0.0 for k in kinds}

    def _mix(self, procs):
        vals = [p.value for p in procs.values()]
        return float(np.logaddexp.reduce(vals) - math.log(len(vals)))

    def update(self, x, z=None):
        """Feed one replicate; return "pass", "fail" or None."""
        if not self.a - 1e-12 <= x <= self.b + 1e-12:
            raise ValueError(f"statistic {x} outside declared bounds")
        ys = {0.0: (x, self.a, self.b, 0.0)}
        if self.coef is not None:
            s = self.spec
            if np.any(z < s.zlo - 1e-12) or np.any(z > s.zhi + 1e-12):
                raise ValueError(f"control variate {z} outside declared box")
            c_hat = self.coef.current()
            for k in self.kinds:
                if k == 0.0:
                    continue
                c = k * c_hat
                lo_cz, hi_cz = box_extremes(c, s.zlo, s.zhi, s.zeta)
                y = x - float(c @ (z - s.zeta))
                ys[k] = (y, self.a - hi_cz, self.b - lo_cz, float(np.abs(c) @ s.eps))
            self.coef.observe(x, z)
        self.n += 1
        for k in self.kinds:
            self.sum_y[k] += ys[k][0]
        for procs in self.pass_procs + self.fail_procs:
            for k, p in procs.items():
                p.update(*ys[k])
        # point estimate for the tolerance rule: the CV-adjusted mean when used
        est_kind = max(self.kinds)
        estimate = self.sum_y[est_kind] / self.n
        rule = bool(passes_tolerance_rule(estimate, self.config))
        fail_log = np.logaddexp.reduce([self._mix(p) for p in self.fail_procs]) - self.fail_offset
        if fail_log >= self.log_fail:
            self.ok_rejected = True
        for i, procs in enumerate(self.pass_procs):
            if self._mix(procs) >= self.log_pass:
                self.pass_done[i] = True
        if all(self.pass_done) and rule:
            return "pass"
        if self.ok_rejected and not rule:
            return "fail"
        return None


def run_stream(test: CVSequentialTest, xs, zs=None, n_max=100_000):
    """Feed replicates until a verdict; return (verdict, replicates used)."""
    for i in range(min(len(xs), n_max)):
        d = test.update(float(xs[i]), None if zs is None else np.asarray(zs[i], dtype=float))
        if d is not None:
            return d, i + 1
    return None, min(len(xs), n_max)


def config_from_claim(claim, **override) -> TestConfig:
    c = dict(claim)
    c.update(override)
    return TestConfig(
        expected=c["expected"],
        tol=c["atol"],
        failure_prob=c["failure_prob"],
        miss_prob=c["miss_prob"],
        side=c["side"],
        bounds=tuple(c["bounds"]),
    )
