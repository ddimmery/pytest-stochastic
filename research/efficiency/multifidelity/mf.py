"""A valid sequential test of E[f_L] built from per-level anytime-valid evidence.

Telescoping: E[f_L] = sum_k mu_k, where level 0 is the metric of a replicate
truncated at checkpoint l_0 and level k >= 1 is the correction
f_{l_k} - f_{l_{k-1}} of a coupled replicate run to l_k (its prefix gives
f_{l_{k-1}}).  Every replicate is assigned to exactly one level, by any rule
that depends only on the past (predictable allocation), so level samples are
independent given the allocation.

Combining the levels (the "split-infimum" e-process)
------------------------------------------------------
To reject H: sum_k mu_k <= m we need evidence against every way of splitting
m between the levels.  Cover the null values of levels 0..K-2 by cells
[g_j, g_j + h] of a grid with spacing h over each level's declared range.
For a cell (j_0, ..., j_{K-2}) evaluate

    level k < K-1 at the cell's upper end      v_k = g_{j_k} + h,
    the last level at                          v_K = m - sum_k g_{j_k},

each with the existing one-sided e-process for "mean <= v" (sequential.py's
families: betting under bounds, Catoni under a variance).  If the truth
(mu_0, ..., mu_{K-1}) satisfies sum mu <= m, it lies in some cell, and in that
cell mu_k <= v_k for *every* level (mu_{K-1} <= m - sum_{k<K-1} mu_k <=
m - sum g_{j_k}).  Each evaluated process is therefore a test supermartingale
under the truth, and so is their product (one factor per sample, each with
conditional mean <= 1 since a sample enters only its own level).  The
combined evidence

    E_t = min over cells of prod_k E_{k,t}(v_k(cell))

is at most that product at every t, so Ville's inequality gives
P(sup_t E_t >= 1/beta) <= beta: an anytime-valid test of the composite null,
for any predictable allocation.  No monotonicity in the null and no union
bound across levels is needed; the grid only costs power (the nulls are
evaluated up to h, resp. (K-1) h, too high).

For a null of the form "mean >= m" everything is mirrored (data and bounds
negated).  Pass / fail follow SequentialTest: pass once every BAD region is
rejected at 1/beta and the multilevel estimate sum_k mean_k satisfies the
tolerance rule; fail once OK is rejected at 1/alpha (two-sided: through the
average of the two one-sided combined processes) and the estimate fails it.
There is no fixed-n fallback here: a test that reaches the cost cap is
reported undecided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pytest_stochastic.sequential import (
    OneSidedEProcess,
    bad_regions,
    ok_nulls,
    passes_tolerance_rule,
)
from pytest_stochastic.validation import validate_and_build_config


@dataclass
class Level:
    """Declarations for one level's samples (f_{l_0}, or a correction)."""

    bounds: tuple[float, float] | None = None  # checked on every sample of the level
    variance: float | None = None  # trusted


def make_config(claim, **over):
    c = dict(claim)
    c.update(over)
    return validate_and_build_config(
        expected=c["expected"],
        atol=c["atol"],
        failure_prob=c["failure_prob"],
        miss_prob=c["miss_prob"],
        bounds=c.get("bounds"),
        variance=c.get("variance"),
        side=c["side"],
    )


class NullGrid:
    """One-sided e-processes for H: mean <= v at many nulls v, vectorised.

    For each null the mixture components are exactly those
    OneSidedEProcess(v, +1, gap, props) uses (same lambdas and weights)."""

    def __init__(self, nulls, gap, props, zero_weight=0.0):
        self.nulls = np.asarray(nulls, dtype=float)
        G = len(self.nulls)
        comps = []  # per null: list of (kind, lam, logw, pen, p)
        self.degenerate = np.zeros(G, bool)
        self.vacuous = np.zeros(G, bool)
        for i, v in enumerate(self.nulls):
            e = OneSidedEProcess(v, 1, gap, props)
            self.degenerate[i] = e._degenerate
            rows = []
            shrink = math.log1p(-zero_weight) if zero_weight > 0 else 0.0
            for fam, lw in zip(e._families, e._log_weights, strict=True):
                for j in range(len(fam.lambdas)):
                    rows.append((fam.kind, fam.lambdas[j], lw[j] + shrink, fam.penalty[j], fam.p))
            if rows and zero_weight > 0:
                # a "no bet" component: caps the loss at log(zero_weight)
                rows.append(("betting", 0.0, math.log(zero_weight), 0.0, 2.0))
            self.vacuous[i] = not rows and not e._degenerate
            comps.append(rows)
        J = max(1, max(len(r) for r in comps))
        self.lam = np.zeros((G, J))
        self.logw = np.full((G, J), -np.inf)
        self.pen = np.zeros((G, J))
        self.catoni = np.zeros((G, J), bool)
        for i, rows in enumerate(comps):
            for j, (kind, lam, lw, pen, p) in enumerate(rows):
                assert kind in ("betting", "catoni") and p == 2.0
                self.lam[i, j], self.logw[i, j], self.pen[i, j] = lam, lw, pen
                self.catoni[i, j] = kind == "catoni"
        self.reset()

    def reset(self):
        self.wealth = np.zeros_like(self.lam)
        self.refuted = np.zeros(len(self.nulls), bool)
        self.n = 0

    def increments(self, x):
        y = x - self.nulls
        u = self.lam * y[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            bet = np.log1p(np.maximum(u, -1.0))
            au = np.abs(u)
            cat = np.sign(u) * np.log1p(au + au * au / 2.0) - self.pen
        return np.where(self.catoni, cat, bet), y > 0

    def update(self, x):
        inc, pos = self.increments(x)
        self.wealth += inc
        self.refuted |= self.degenerate & pos
        self.n += 1

    def log_e(self, wealth=None, refuted=None):
        w = self.wealth if wealth is None else wealth
        r = self.refuted if refuted is None else refuted
        a = w + self.logw
        peak = a.max(axis=1)
        safe = np.where(np.isfinite(peak), peak, 0.0)
        with np.errstate(divide="ignore", over="ignore"):
            out = safe + np.log(np.exp(a - safe[:, None]).sum(axis=1))
        out = np.where(self.vacuous, 0.0, out)
        out = np.where(self.degenerate, np.where(r, np.inf, 0.0), out)
        return out

    def log_e_if(self, x):
        """log e-values after a hypothetical extra sample x (state unchanged)."""
        inc, pos = self.increments(x)
        return self.log_e(self.wealth + inc, self.refuted | (self.degenerate & pos))


def _minplus(a, b):
    """c[J] = min_{i + j = J} a[i] + b[j]."""
    out = np.full(len(a) + len(b) - 1, np.inf)
    for i, ai in enumerate(a):
        np.minimum(out[i : i + len(b)], ai + b, out=out[i : i + len(b)])
    return out


class CombinedNull:
    """Split-infimum e-process for H: sum_k mu_k <= m (after orientation)."""

    def __init__(self, m, orient, levels, gap, h, zero_weight=0.0):
        self.orient = orient  # +1, or -1 to test sum mu >= m via negated data
        self.K = len(levels)
        m = orient * m
        props, los = [], []
        for lv in levels:
            p = {}
            if lv.bounds is not None:
                lo, hi = sorted((orient * lv.bounds[0], orient * lv.bounds[1]))
                p["bounds"] = (lo, hi)
                los.append(lo)
            else:
                los.append(None)
            if lv.variance is not None:
                p["variance"] = lv.variance
            props.append(p)
        self.grids = []
        self.sizes = []
        for k in range(self.K - 1):
            if props[k].get("bounds") is None:
                raise ValueError("every level but the last needs bounds (to grid its nulls)")
            lo, hi = props[k]["bounds"]
            G = max(1, math.ceil((hi - lo) / h - 1e-9))
            self.sizes.append(G)
            self.grids.append(
                NullGrid(lo + h * np.arange(1, G + 1), gap, props[k], zero_weight)
            )
        nJ = sum(s - 1 for s in self.sizes) + 1
        base = m - sum(los[: self.K - 1])
        self.grids.append(NullGrid(base - h * np.arange(nJ), gap, props[-1], zero_weight))

    def reset(self):
        for g in self.grids:
            g.reset()
        self.vals = [g.log_e() for g in self.grids]
        self.value = self.combine(self.vals)

    def update(self, k, x):
        self.grids[k].update(self.orient * x)
        self.vals[k] = self.grids[k].log_e()
        self.value = self.combine(self.vals)

    def combine(self, vals):
        acc = vals[0]
        for v in vals[1:-1]:
            acc = _minplus(acc, v)
        tot = acc + vals[-1]
        return float(np.min(tot))

    def log_e(self):
        return self.value

    def log_e_if(self, k, x):
        vals = list(self.vals)
        vals[k] = self.grids[k].log_e_if(self.orient * x)
        return self.combine(vals)


class MultilevelTest:
    """Sequential pass/fail decision from multilevel samples.

    levels[k] declares level k (k = 0: the truncated metric; k >= 1: the
    corrections).  Budgets alpha, beta go entirely to the sequential stage."""

    def __init__(self, config, levels, alpha=None, beta=None, h=None, zero_weight=None):
        self.config = config
        self.levels = levels
        self.alpha = config.failure_prob if alpha is None else alpha
        self.beta = config.miss_prob if beta is None else beta
        mu0, tol = config.expected, config.tol
        h = tol / 10 if h is None else h
        if zero_weight is None:
            # With three or more levels the split-infimum compounds the
            # losses of near-null bets; a "no bet" component bounds them.
            zero_weight = 0.0 if len(levels) <= 2 else 0.25
        self.pass_tests, self.fail_tests = [], []
        for (bad, sign), (ok, ok_sign) in zip(bad_regions(config), ok_nulls(config), strict=True):
            self.pass_tests.append(
                CombinedNull(bad, sign, levels, max(abs(mu0 - bad), tol), h, zero_weight)
            )
            far = mu0 - sign * 2.0 * tol
            self.fail_tests.append(
                CombinedNull(ok, ok_sign, levels, max(abs(far - ok), tol), h, zero_weight)
            )
        self.thr_pass = math.log(1 / self.beta) + 1e-9
        self.thr_fail = math.log(1 / self.alpha) + 1e-9
        self.reset()

    def reset(self):
        for t in self.pass_tests + self.fail_tests:
            t.reset()
        self.sums = np.zeros(len(self.levels))
        self.counts = np.zeros(len(self.levels), int)
        self.samples = [[] for _ in self.levels]
        self.pass_done = [False] * len(self.pass_tests)
        self.ok_rejected = False

    # -- evidence --------------------------------------------------------
    def _fail_log(self, vals):
        return float(np.logaddexp.reduce(vals) - math.log(len(vals)))

    def progress(self, k=None, x=None):
        """max(pass progress, fail progress) as fractions of the thresholds."""
        pv = [
            (1.0 if done else (t.log_e() if k is None else t.log_e_if(k, x)) / self.thr_pass)
            for t, done in zip(self.pass_tests, self.pass_done, strict=True)
        ]
        fv = [t.log_e() if k is None else t.log_e_if(k, x) for t in self.fail_tests]
        return max(min(pv), self._fail_log(fv) / self.thr_fail)

    @property
    def estimate(self):
        return float(np.sum(self.sums / np.maximum(self.counts, 1)))

    def update(self, k, x):
        """Add sample x to level k; return 'pass', 'fail', 'violation' or None."""
        b = self.levels[k].bounds
        if b is not None and not (b[0] - 1e-12 <= x <= b[1] + 1e-12):
            self.counts[k] += 1  # the replicate that revealed the violation
            return "violation"
        self.sums[k] += x
        self.counts[k] += 1
        self.samples[k].append(x)
        for t in self.pass_tests + self.fail_tests:
            t.update(k, x)
        for i, t in enumerate(self.pass_tests):
            if not self.pass_done[i] and t.log_e() >= self.thr_pass:
                self.pass_done[i] = True
        if not self.ok_rejected:
            if self._fail_log([t.log_e() for t in self.fail_tests]) >= self.thr_fail:
                self.ok_rejected = True
        if self.counts.min() == 0:
            return None
        rule = bool(passes_tolerance_rule(self.estimate, self.config))
        if all(self.pass_done) and rule:
            return "pass"
        if self.ok_rejected and not rule:
            return "fail"
        return None


# ---------------------------------------------------------------------------
# Predictable allocation rules
# ---------------------------------------------------------------------------


def alloc_greedy(test: MultilevelTest, costs, n_hyp=3):
    """Next level = largest expected gain in decision progress per unit cost,
    the gain estimated by replaying the level's most recent samples as
    hypothetical next samples.  Uses only the past: predictable."""
    for k in range(len(costs)):
        if test.counts[k] == 0:
            return k
    now = test.progress()
    best, arg = -np.inf, None
    for k, c in enumerate(costs):
        hyp = test.samples[k][-n_hyp:]
        gain = np.mean([test.progress(k, x) - now for x in hyp])
        if gain / c > best:
            best, arg = gain / c, k
    if best <= 0:  # no level looks useful: fall back to sqrt(V/C) (MLMC) targets
        return alloc_mlmc(test, costs)
    return arg


def alloc_mlmc(test: MultilevelTest, costs):
    """MLMC allocation n_k ~ sqrt(V_k / C_k) with V_k the running variance
    (shrunk towards a quarter of the squared declared range)."""
    for k in range(len(costs)):
        if test.counts[k] == 0:
            return k
    ratios = []
    for k, c in enumerate(costs):
        s = np.asarray(test.samples[k])
        lv = test.levels[k]
        prior = (lv.bounds[1] - lv.bounds[0]) ** 2 / 4 if lv.bounds else (lv.variance or 1.0)
        v = (s.var() * len(s) + prior) / (len(s) + 1)
        ratios.append(test.counts[k] / math.sqrt(v / c))
    return int(np.argmin(ratios))


def run_multilevel(test, draw, costs, rng, alloc=alloc_greedy, max_cost=np.inf):
    """Run one test.  draw(k, rng) -> sample of level k.  Returns
    (outcome, cost, counts) with outcome in pass/fail/violation/undecided."""
    test.reset()
    cost = 0.0
    while cost < max_cost:
        k = alloc(test, costs)
        cost += costs[k]
        out = test.update(k, draw(k, rng))
        if out is not None:
            return out, cost, test.counts.copy()
    return "undecided", cost, test.counts.copy()
