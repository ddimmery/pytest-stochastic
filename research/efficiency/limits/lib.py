"""Shared code for the `limits` thread: floors, KL_inf, e-process designs, harness.

Conventions follow ``pytest_stochastic.sequential``: every one-sided e-process
tests ``H: mean <= m`` on oriented data ``y = sign * (x - m)`` (``sign=-1``
turns it into a test of ``mean >= m``).  A *factory* has the signature of
``OneSidedEProcess``: ``factory(null_mean, sign, gap, properties)`` and returns
a fresh object whose ``update(x)`` returns the running log e-value after each
sample of ``x`` (we only ever call ``update`` once, on a whole sequence).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pytest_stochastic.bounds import second_moment_bound  # noqa: E402
from pytest_stochastic.selection import build_plan  # noqa: E402
from pytest_stochastic.sequential import (  # noqa: E402
    OneSidedEProcess,
    _catoni_family,
    bad_regions,
    ok_nulls,
    passes_tolerance_rule,
)
from pytest_stochastic.validation import validate_and_build_config  # noqa: E402

# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def make_plan(claim: dict, **extra):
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
        sub_gaussian_param=c.get("sub_gaussian_param"),
        symmetric=False,
        moment_bound=None,
        side=c["side"],
    )
    return build_plan(config, dict(config.declared_properties))


def load_pools():
    z = np.load(HERE / "pools.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# 1. Point-mass floors
# ---------------------------------------------------------------------------


def _oriented_support(m, sign, bounds):
    if bounds is None:
        return -math.inf, math.inf
    a, b = bounds
    return (a - m, b - m) if sign == 1 else (m - b, m - a)


def _kearns_saul(p: float) -> float:
    """Optimal sub-Gaussian variance proxy of a Bernoulli(p), unit range."""
    if abs(p - 0.5) < 1e-12:
        return 0.25
    return (1.0 - 2.0 * p) / (2.0 * math.log((1.0 - p) / p))


def p_star(x: float, m: float, sign: int, props: dict) -> float:
    """Largest mass a distribution in ``H: sign*(mean - m) <= 0`` satisfying
    the declarations can put on the single value ``x``.

    Two-point laws ``{x w.p. p, z w.p. 1-p}`` with mean exactly ``m`` are
    extremal: putting all the remaining mass on one point minimises the
    variance (Jensen) and the lowest-reaching point, and a mean further
    inside the null only lowers ``p``.  For ``bounds`` and ``variance`` the
    value is exact (it is the one-sided Chebyshev/Cantelli bound when the
    variance binds); for ``sub_gaussian_param`` it is the largest ``p`` for
    which that two-point law is sigma-sub-Gaussian (Kearns-Saul), a feasible
    point, so the floor derived from it is valid but may be slightly loose.
    """
    d = sign * (x - m)
    if d <= 0:
        return 1.0
    ps = [1.0]
    y_min, _ = _oriented_support(m, sign, props.get("bounds"))
    if y_min >= 0:
        return 0.0  # null forces y == 0: one sample refutes it
    if math.isfinite(y_min):
        ps.append(-y_min / (d - y_min))
    var = second_moment_bound(props)
    if var is not None:
        ps.append(var / (var + d * d))
    sg = props.get("sub_gaussian_param")
    if sg is not None:
        s2 = float(sg) ** 2

        def excess(p):  # proxy of the two-point law minus the declared one
            return (d / (1.0 - p)) ** 2 * _kearns_saul(p) - s2

        # bisection on log p (p can be astronomically small)
        lo_l, hi_l = math.log(1e-300), math.log(1.0 - 1e-12)
        if excess(math.exp(hi_l)) <= 0:
            ps.append(math.exp(hi_l))
        elif excess(math.exp(lo_l)) > 0:
            ps.append(0.0)
        else:
            for _ in range(200):
                mid = (lo_l + hi_l) / 2
                lo_l, hi_l = (mid, hi_l) if excess(math.exp(mid)) <= 0 else (lo_l, mid)
            ps.append(math.exp(lo_l))
    return min(ps)


def floor_n(level: float, p: float) -> float:
    """Minimum (real) number of identical samples to reject at ``level``."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return math.inf
    return math.log(1.0 / level) / math.log(1.0 / p)


def claimed_hypotheses(config):
    """BAD regions and OK nulls as *stated* (no edge adjustment)."""
    mu0, tol = config.expected, config.tol
    bad, ok = [], []
    if config.side in ("two-sided", "greater"):
        bad.append((mu0 - 2 * tol, 1))
        ok.append((mu0, -1))
    if config.side in ("two-sided", "less"):
        bad.append((mu0 + 2 * tol, -1))
        ok.append((mu0, 1))
    return bad, ok


def point_floors(config, props: dict, x: float, *, effective: bool = True):
    """(pass floor, fail floor) for i.i.d. samples all equal to ``x``.

    pass: every BAD region must be rejected at ``miss_prob``; fail: the OK
    hypothesis facing ``x`` must be rejected at ``failure_prob``.
    ``effective=True`` uses the framework's edge-adjusted hypotheses.
    """
    if effective:
        bad, ok = bad_regions(config), ok_nulls(config)
    else:
        bad, ok = claimed_hypotheses(config)
    beta = config.miss_prob
    alpha = config.failure_prob
    pass_floor = max(floor_n(beta, p_star(x, m, s, props)) for m, s in bad)
    fail_floor = min(floor_n(alpha, p_star(x, m, s, props)) for m, s in ok)
    return pass_floor, fail_floor


# ---------------------------------------------------------------------------
# 2. KL_inf (the per-sample information any valid test can extract)
# ---------------------------------------------------------------------------


def kl_inf_bounds(y: np.ndarray, y_min: float, w=None) -> float:
    """KL_inf(P, {E y <= 0, y >= y_min}) for the empirical law of ``y``.

    Honda & Takemura (2010): max over 0 <= lam <= 1/|y_min| of E log(1 + lam y).
    """
    w = np.full(len(y), 1.0 / len(y)) if w is None else w
    if np.dot(w, y) <= 0:
        return 0.0
    cap = 1.0 / -y_min

    def neg(lam):
        return -float(np.dot(w, np.log1p(np.maximum(lam * y, -1.0 + 1e-300))))

    r = optimize.minimize_scalar(
        neg, bounds=(0.0, cap), method="bounded", options={"xatol": cap * 1e-10}
    )
    return max(0.0, -r.fun, -neg(cap))


def _kl_inf_fixed_mean(y, mu, var, lo, hi, w):
    """KL_inf(P, {E y = mu, Var y <= var, y in [lo, hi]}) via its dual:
    max over (l1, c >= 0) of E log(1 + l1 (y - mu) + c ((y - mu)^2 - var))
    with the quadratic non-negative on the support."""
    z = y - mu

    def feasible(l1, c):
        # min of q(t) = 1 + l1 t + c (t^2 - var) over t in [lo - mu, hi - mu]
        a_, b_ = lo - mu, hi - mu
        pts = [a_, b_]
        if c > 0:
            pts.append(min(max(-l1 / (2 * c), a_), b_))
        vals = []
        for t in pts:
            if math.isinf(t):
                if c > 0:
                    continue
                if (t > 0 and l1 < 0) or (t < 0 and l1 > 0):
                    return False
                continue
            vals.append(1 + l1 * t + c * (t * t - var))
        return min(vals) >= -1e-12 if vals else True

    def neg(theta):
        l1, logc = theta
        c = math.exp(logc)
        if not feasible(l1, c):
            return 1e6
        q = 1 + l1 * z + c * (z * z - var)
        if np.any(q <= 0):
            return 1e6
        return -float(np.dot(w, np.log(q)))

    best = 0.0
    scale = 1.0 / math.sqrt(var)
    for l1 in np.linspace(-2, 2, 9) * scale:
        for logc in np.log(np.array([1e-4, 1e-2, 0.1, 0.5, 0.9, 0.99]) / var):
            if neg((l1, logc)) >= 1e6:
                continue
            r = optimize.minimize(
                neg,
                (l1, logc),
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
            )
            best = max(best, -r.fun)
    return best


def kl_inf_variance(y, var, bounds=(-math.inf, math.inf), w=None, mu_grid=None):
    """KL_inf(P, {E y <= 0, Var y <= var, y in bounds}): minimise the
    fixed-mean value over mean <= 0 (a coarse scan; the minimum is at 0 in
    every case we met)."""
    w = np.full(len(y), 1.0 / len(y)) if w is None else w
    if np.dot(w, y) <= 0:
        return 0.0
    lo, hi = bounds
    mus = [0.0] if mu_grid is None else mu_grid
    return min(_kl_inf_fixed_mean(y, mu, var, lo, hi, w) for mu in mus)


# ---------------------------------------------------------------------------
# 3. E-process designs
# ---------------------------------------------------------------------------


def _lse(cols: np.ndarray, logw: np.ndarray) -> np.ndarray:
    a = cols + logw[None, :]
    peak = np.max(a, axis=1)
    safe = np.where(np.isfinite(peak), peak, 0.0)
    with np.errstate(divide="ignore"):
        return safe + np.log(np.exp(a - safe[:, None]).sum(axis=1))


def betting_paths(y, lambdas):
    with np.errstate(divide="ignore"):
        return np.cumsum(np.log1p(np.maximum(y[:, None] * lambdas[None, :], -1.0)), axis=0)


def cantelli_paths(y, us, var):
    """Cumulative log of prod ((y_i + u)_+)^2 / (var + u^2), one column per u."""
    t = np.maximum(y[:, None] + us[None, :], 0.0)
    with np.errstate(divide="ignore"):
        return np.cumsum(2.0 * np.log(t) - np.log(var + us**2)[None, :], axis=0)


def subg_paths(y, lambdas, var):
    return np.cumsum(y[:, None] * lambdas[None, :] - lambdas[None, :] ** 2 * var / 2.0, axis=0)


def catoni_paths(y, var, gap):
    fam = _catoni_family(2.0, var, gap)
    return np.cumsum(fam.increments(y), axis=0), fam.log_weights


def plugin_betting_path(y, cap, y_max, prior_mean, prior_var, c=1.0, n0=1.0):
    """Predictable plug-in (aGRAPA-style) bet, valid for any predictable lam in
    [0, cap]: lam_t = clip(mhat / (vhat + mhat^2), 0, c*cap) with
    shrinkage-to-prior running moments (n0 pseudo-observations)."""
    n = len(y)
    out = np.empty(n)
    s, s2, k = n0 * prior_mean, n0 * (prior_var + prior_mean**2), n0
    logw = 0.0
    for i in range(n):
        mh = s / k
        vh = max(s2 / k - mh * mh, 1e-300)
        lam = 0.0 if mh <= 0 else min(c * cap, mh / (vh + mh * mh))
        f = 1.0 + lam * y[i]
        logw += math.log(f) if f > 0 else -math.inf
        out[i] = logw
        s += y[i]
        s2 += y[i] ** 2
        k += 1
    return out


def grapa_path(y, cap, prior_y, c=1.0):
    """Predictable empirical-Kelly bet (GRAPA, Waudby-Smith & Ramdas 2024):
    lam_t = argmax_{0 <= lam <= c cap} [log(1 + lam prior_y) + sum_{i<t} log(1 + lam y_i)].
    Any predictable lam in [0, cap] gives a test supermartingale."""
    n = len(y)
    out = np.empty(n)
    past = [prior_y]
    logw = 0.0
    hi_lam = c * cap
    for i in range(n):
        arr = np.asarray(past)

        # derivative of the concave objective; positive at hi -> take hi
        def deriv(lam):
            return float(np.sum(arr / (1.0 + lam * arr)))

        if deriv(0.0) <= 0:
            lam = 0.0
        elif deriv(hi_lam * (1 - 1e-12)) >= 0:
            lam = hi_lam
        else:
            lam = optimize.brentq(deriv, 0.0, hi_lam * (1 - 1e-12), xtol=1e-12 * hi_lam)
        f = 1.0 + lam * y[i]
        logw += math.log(f) if f > 0 else -math.inf
        out[i] = logw
        if logw == -math.inf:  # bankrupt for good
            out[i:] = -math.inf
            break
        past.append(y[i])
    return out


@dataclass
class Design:
    """A one-sided e-process recipe.

    Family weights are relative; families that do not apply (no variance
    declared, etc.) are dropped and the rest renormalised.
    """

    name: str
    w_bet: float = 1.0
    cap_weight: float = 0.5  # within-betting weight on the cap bet
    bet_grid: str = "framework"  # "framework" | "cap"
    w_plugin: float = 0.0
    w_grapa: float = 0.0
    grapa_c: float = 1.0
    w_catoni: float = 1.0
    w_cantelli: float = 0.0
    cantelli_mult: tuple = (1.0, 2.0, 4.0)  # u = var / (mult * gap)
    w_subg: float = 1.0

    def __call__(self, null_mean, sign, gap, props):
        return _DesignProcess(self, null_mean, sign, gap, props)


class _DesignProcess:
    def __init__(self, d: Design, m, sign, gap, props):
        self.d, self.m, self.sign, self.gap = d, float(m), sign, gap
        self.props = props
        self.var = second_moment_bound(props)
        self.sg = props.get("sub_gaussian_param")
        self.y_min, self.y_max = _oriented_support(self.m, sign, props.get("bounds"))

    def update(self, x):
        y = self.sign * (np.asarray(x, float) - self.m)
        n = len(y)
        d = self.d
        if self.y_min >= 0:  # degenerate null: one positive sample refutes
            return np.where(np.logical_or.accumulate(y > 0), np.inf, 0.0)
        fams = []  # (weight, log-path)
        bounded = math.isfinite(self.y_min) and self.y_max > 0
        if bounded and d.w_bet > 0:
            cap = min(1.0 / -self.y_min, 1e300)
            if d.bet_grid == "cap":
                lam, lw = np.array([cap]), np.array([0.0])
            else:
                worst = (self.y_max - self.y_min) ** 2 / 4
                v_hi = worst if self.var is None else min(self.var, worst)
                lam_lo = self.gap / (v_hi + self.gap**2)
                if lam_lo >= cap:
                    lam = np.array([cap / 2, cap])
                else:
                    j = min(12, max(2, 1 + math.ceil(math.log2(cap) - math.log2(lam_lo))))
                    lam = np.geomspace(lam_lo, cap, j)
                    lam[-1] = cap
                w = np.full(len(lam), (1 - d.cap_weight) / (len(lam) - 1))
                w[-1] = d.cap_weight
                lam, lw = lam[w > 0], np.log(w[w > 0])
            fams.append((d.w_bet, _lse(betting_paths(y, lam), lw)))
        if bounded and d.w_plugin > 0:
            cap = 1.0 / -self.y_min
            # Optimistic prior (one pseudo-observation at the design gap, no
            # spread): the first bet is the largest allowed, as an expensive,
            # well-behaved statistic wants; the data take over from there.
            fams.append((d.w_plugin, plugin_betting_path(y, cap, self.y_max, self.gap, 0.0)))
        if bounded and d.w_grapa > 0:
            cap = 1.0 / -self.y_min
            fams.append((d.w_grapa, grapa_path(y, cap, self.gap, d.grapa_c)))
        if self.var is not None and d.w_catoni > 0:
            paths, lw = catoni_paths(y, self.var, self.gap)
            fams.append((d.w_catoni, _lse(paths, lw)))
        if self.var is not None and d.w_cantelli > 0:
            us = self.var / (self.gap * np.asarray(d.cantelli_mult, float))
            lw = np.full(len(us), -math.log(len(us)))
            fams.append((d.w_cantelli, _lse(cantelli_paths(y, us, self.var), lw)))
        if self.sg is not None and d.w_subg > 0:
            s2 = float(self.sg) ** 2
            lam = (self.gap / s2) * np.array([1.0, 2.0, 4.0])
            w = 0.5 ** np.arange(3)
            fams.append((d.w_subg, _lse(subg_paths(y, lam, s2), np.log(w / w.sum()))))
        if not fams:
            return np.zeros(n)
        tot = sum(w for w, _ in fams)
        cols = np.stack([p for _, p in fams], axis=1)
        return _lse(cols, np.log(np.array([w / tot for w, _ in fams])))


FRAMEWORK = OneSidedEProcess


# ---------------------------------------------------------------------------
# 4. Harness: the framework's stopping rule with a pluggable e-process
# ---------------------------------------------------------------------------


def decide(xs: np.ndarray, plan, factory, alpha=None, beta=None):
    """Run the sequential rule of ``SequentialTest`` on the sequence ``xs``.

    Returns ``(verdict, n)``; ``(None, len(xs))`` when undecided.
    """
    config = plan.config
    alpha = plan.alpha_seq if alpha is None else alpha
    beta = plan.beta_seq if beta is None else beta
    mu0, tol = config.expected, config.tol
    n = len(xs)
    run_mean = np.cumsum(xs) / np.arange(1, n + 1)
    rule = passes_tolerance_rule(run_mean, config)
    regs, oks = bad_regions(config), ok_nulls(config)
    bad_rej = np.ones(n, bool)
    fail_logs = []
    for (bad, sign), (ok, ok_sign) in zip(regs, oks, strict=True):
        le = factory(bad, sign, max(abs(mu0 - bad), tol), plan.properties).update(xs)
        bad_rej &= np.logical_or.accumulate(le >= math.log(1 / beta) + 1e-9)
        far = mu0 - sign * 2 * tol
        fail_logs.append(factory(ok, ok_sign, max(abs(far - ok), tol), plan.properties).update(xs))
    fl = fail_logs[0] if len(fail_logs) == 1 else np.logaddexp(*fail_logs)
    fl = fl - math.log(len(fail_logs))
    ok_rej = np.logical_or.accumulate(fl >= math.log(1 / alpha) + 1e-9)
    stop_pass, stop_fail = bad_rej & rule, ok_rej & ~rule
    stop = stop_pass | stop_fail
    if not stop.any():
        return None, n
    i = int(np.argmax(stop))
    return ("pass" if stop_pass[i] else "fail"), i + 1


def simulate(pool, plan, factory, trials=200, seed=0, alpha=None, beta=None, draw=None):
    """Replicates used and verdicts over ``trials`` bootstrap sequences from ``pool``
    (or from ``draw(rng, n)`` if given).  Undecided sequences are extended up
    to ``plan.n_max``; at the cap the fixed rule is approximated by the
    tolerance rule on the sample mean."""
    rng = np.random.default_rng(seed)
    ns, verdicts = [], []
    for _ in range(trials):
        length = 64
        sub = rng.integers(2**63)
        while True:
            r = np.random.default_rng(sub)
            xs = draw(r, length) if draw is not None else r.choice(pool, size=length)
            v, n = decide(xs, plan, factory, alpha, beta)
            if v is not None or length >= plan.n_max:
                break
            length = min(plan.n_max, 4 * length)
        if v is None:
            xs = xs[: plan.n_max]
            v = "pass" if bool(passes_tolerance_rule(xs.mean(), plan.config)) else "fail"
            n = plan.n_max
        ns.append(n)
        verdicts.append(v)
    ns = np.array(ns)
    return ns, np.array([v == "pass" for v in verdicts])
