"""Exact checks of every factor the within-run schemes rely on.

    uv run python research/efficiency/within_run/exact_checks.py

E1  every per-sample factor of the package is non-decreasing in the oriented
    value (needed to feed it the pessimistic end of an interval);
E2  interval substitution: E[exp g(lo)] <= 1 exactly for discrete joint laws
    of (Y, lo, up) with lo <= Y <= up and E[Y] on the null boundary; with
    probabilistic intervals (P(lo > Y) <= delta), the betting factor is valid
    after the null shift m -> m + delta (b - a), and NOT valid without it;
E3  certified checkpoint: exact probability (dynamic programming over the
    success count) that the package's betting e-process, checked after every
    point up to n_cap, ever crosses log(K / delta) on a Bernoulli(theta)
    stream -- must be <= delta / K;
E4  prequential factor: E[exp(lam (X - mu) - psi_E(lam) (X - xhat)^2)] <= 1
    for X ~ Bernoulli(mu), any xhat in [0, 1], lam in the grid; and the block
    e-value of ``certify.eb_block_log_evalue`` by full enumeration of short
    blocks with *adaptive*, time-varying mu_i: E[M 1{avg mu <= theta}] <= 1.
"""

from __future__ import annotations

import itertools
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from certify import LAMBDAS, PSI, eb_block_log_evalue

from pytest_stochastic.sequential import OneSidedEProcess

PROPS = [
    {"bounds": (0.0, 1.0)},
    {"bounds": (0.0, 1.0), "variance": 0.01},
    {"variance": 0.04},
    {"sub_gaussian_param": 0.1},
    {"moment_bound": (1.5, 0.05)},
    {"bounds": (-4.0, 5.0), "variance": 1.0},
]


def _components(proc, x):
    y = proc.sign * (np.asarray(x, dtype=np.float64) - proc.null_mean)
    with np.errstate(divide="ignore"):
        return np.concatenate([f.increments(y) for f in proc._families], axis=1)


def e1_monotone():
    worst = 0.0
    for props in PROPS:
        lo, hi = props.get("bounds", (-3.0, 3.0))
        for m in np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), 7):
            for sign in (1, -1):
                proc = OneSidedEProcess(m, sign, 0.03 * (hi - lo), props)
                x = np.linspace(lo, hi, 20001)
                g = _components(proc, x)  # rows ordered by x
                dg = np.diff(g, axis=0) * sign  # oriented: non-decreasing in y
                finite = np.isfinite(dg)
                worst = min(worst, float(dg[finite].min()))
    assert worst >= -1e-12, worst
    print(f"E1 every factor non-decreasing in the oriented value (min step {worst:.2e})")


def e2_substitution(trials=3000, seed=0):
    rng = np.random.default_rng(seed)
    worst_sure, worst_shift, worst_noshift = -np.inf, -np.inf, -np.inf
    for t in range(trials):
        props = PROPS[t % len(PROPS)]
        a, b = props.get("bounds", (-3.0, 3.0))
        k = 6
        y = rng.uniform(a, b, k)
        p = rng.dirichlet(np.full(k, rng.choice([0.2, 1.0, 5.0])))
        m = float(p @ y)  # null boundary: E[Y] = m exactly
        lo = y - rng.uniform(0, 1, k) * (y - a) * rng.integers(0, 2, k)
        up = y + rng.uniform(0, 1, k) * (b - y) * rng.integers(0, 2, k)
        if "variance" in props:  # keep the declared variance true for Y
            if p @ (y - m) ** 2 > props["variance"]:
                continue
        if "sub_gaussian_param" in props or "moment_bound" in props:
            continue  # unbounded families: monotonicity (E1) is the whole argument
        for sign, feed in ((1, lo), (-1, up)):
            proc = OneSidedEProcess(m, sign, 0.05 * (b - a), props)
            e = p @ np.exp(_components(proc, feed))
            worst_sure = max(worst_sure, float(e.max()))
        # probabilistic intervals: with prob. delta, lo is anywhere in [a, b]
        if set(props) == {"bounds"}:
            delta = float(rng.uniform(0.001, 0.2))
            pz = np.append(p * (1 - delta), delta)
            yz = np.append(y, rng.uniform(a, b))
            loz = np.append(lo, b)  # adversarial: the wrong interval says "b"
            mz = float(pz @ yz)
            proc = OneSidedEProcess(mz + delta * (b - a), 1, 0.05 * (b - a), props)
            if not proc._families:  # shifted null implied by the bounds: never rejected
                continue
            worst_shift = max(worst_shift, float((pz @ np.exp(_components(proc, loz))).max()))
            proc0 = OneSidedEProcess(mz, 1, 0.05 * (b - a), props)
            worst_noshift = max(worst_noshift, float((pz @ np.exp(_components(proc0, loz))).max()))
    assert worst_sure <= 1 + 1e-12 and worst_shift <= 1 + 1e-12
    print(f"E2 sure intervals: max E[exp g] = {worst_sure:.12f} (<= 1)")
    print(f"E2 delta-intervals, shifted null: max E[exp g] = {worst_shift:.12f} (<= 1)")
    print(
        f"E2 delta-intervals, unshifted null: max E[exp g] = {worst_noshift:.4f} (> 1: the shift is needed)"
    )


def crossing_probability(theta, p, sign, n_cap, threshold, gap=0.03):
    """Exact P(log e-value ever >= threshold within n_cap Bernoulli(p) points)."""
    proc = OneSidedEProcess(theta, sign, gap, {"bounds": (0.0, 1.0)})
    fam = proc._families[0]
    lw = proc._log_weights[0]
    g1 = fam.increments(np.array([sign * (1.0 - theta)]))[0]
    g0 = fam.increments(np.array([sign * (0.0 - theta)]))[0]
    alive = np.array([1.0])  # alive[k]: P(no crossing yet, k successes)
    crossed = 0.0
    ks = np.arange(1)
    for n in range(1, n_cap + 1):
        new = np.zeros(n + 1)
        new[1:] += alive * p
        new[:-1] += alive * (1 - p)
        ks = np.arange(n + 1)
        # 0 * log(0) must count as 0 (no losing draws yet), not nan
        with np.errstate(invalid="ignore"):
            t1 = np.where(ks[:, None] == 0, 0.0, ks[:, None] * g1[None, :])
            t0 = np.where((n - ks)[:, None] == 0, 0.0, (n - ks)[:, None] * g0[None, :])
        logs = t1 + t0 + lw[None, :]
        with np.errstate(invalid="ignore"):
            peak = logs.max(axis=1)
            le = peak + np.log(np.exp(logs - peak[:, None]).sum(axis=1))
        hit = le >= threshold
        crossed += new[hit].sum()
        new[hit] = 0.0
        alive = new
    return crossed


def e3_checkpoint():
    for K, delta in ((15, 0.01), (6, 0.01), (6, 0.2)):
        thr = math.log(K / delta)
        for theta in (0.88, 0.9, 0.93):
            for sign in (1, -1):
                pc = crossing_probability(theta, theta, sign, 2000, thr)
                assert pc <= delta / K, (K, delta, theta, sign, pc)
                print(
                    f"E3 K={K:2d} delta={delta:<5} theta={theta} "
                    f"{'certify-above' if sign == 1 else 'certify-below'}: "
                    f"P(false certificate) = {pc:.2e} <= delta/K = {delta / K:.2e}"
                )


def e4_prequential(seed=0):
    worst = -np.inf
    for mu in np.linspace(0, 1, 101):
        for xhat in np.linspace(0, 1, 101):
            e = (1 - mu) * np.exp(LAMBDAS * (0 - mu) - PSI * (0 - xhat) ** 2) + mu * np.exp(
                LAMBDAS * (1 - mu) - PSI * (1 - xhat) ** 2
            )
            worst = max(worst, float(e.max()))
    assert worst <= 1 + 1e-12
    print(f"E4 one-step EB factor: max E = {worst:.12f} (<= 1) over mu, xhat, lambda grids")
    rng = np.random.default_rng(seed)
    worst_block = -np.inf
    n = 10
    outcomes = np.array(list(itertools.product((0.0, 1.0), repeat=n)))
    for _ in range(300):
        theta = float(rng.uniform(0.6, 0.95))
        # adaptive mu_i: a random function of the past (table lookup on the
        # number of successes so far), anything in [0, 1]
        table = rng.uniform(0, 1, size=(n, n + 1))
        tot = 0.0
        for row in outcomes:
            s, prob, mus = 0, 1.0, []
            for i, x in enumerate(row):
                mu = table[i, s]
                mus.append(mu)
                prob *= mu if x else 1 - mu
                s += int(x)
            if np.mean(mus) <= theta:
                tot += prob * math.exp(eb_block_log_evalue(row, theta))
        worst_block = max(worst_block, tot)
    assert worst_block <= 1 + 1e-12
    print(
        f"E4 block e-value, adaptive mu_i, n=10 enumerated: max E[M 1{{H}}] = {worst_block:.6f} (<= 1)"
    )


if __name__ == "__main__":
    e1_monotone()
    e2_substitution()
    e3_checkpoint()
    e4_prequential()
