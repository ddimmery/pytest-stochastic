"""Exact one-step checks E[exp g] <= 1 for every new factor in this thread.

For discrete laws the conditional expectation of a factor is a finite sum,
so the supermartingale property can be checked exactly (to rounding), as
``tests/test_sequential.py`` does for the framework's own factors.

1. Control-variate betting factor ``1 + lam_i (Y_i - m_i)`` with predictable
   coefficient ``c`` (arbitrary, including huge), predictable range from the
   declared boxes, and an approximately known mean (``zeta`` off by up to
   ``eps``, null shifted by ``|c| . eps``).  Random joint laws of (X, Z) with
   ``E X`` exactly at the null boundary ``m`` (the worst case).
2. Per-member betting on antithetic pairs: valid when ``Cov(X1, X2) <= 0``
   (checked exactly on random exchangeable negatively correlated pairs), and
   a counterexample when the covariance is positive.
3. Stratified cycles: the product of a fixed-lam factor over one draw from
   each of K equal-probability strata (checked exactly), decision only at
   cycle ends.
4. Monotonicity in the null of the fixed-grid betting process (used by the
   regression test whose null comes from a confidence sequence).

    uv run python research/efficiency/variance_reduction/check_validity.py
"""

from __future__ import annotations

import numpy as np
from anytime import PredictableBetting, box_extremes

TOL = 1e-12


def random_joint(rng, a, b, k, K):
    """Random discrete law of (X, Z) on K atoms with X in [a, b], Z in a box."""
    zlo = rng.uniform(-3, 0, size=k)
    zhi = zlo + rng.uniform(0.01, 5, size=k)
    xs = rng.uniform(a, b, size=K)
    # skewed atoms: sometimes put some atoms on the edges
    edge = rng.random(K) < 0.3
    xs[edge] = rng.choice([a, b], size=edge.sum())
    zs = rng.uniform(zlo, zhi, size=(K, k))
    zedge = rng.random((K, k)) < 0.3
    zs[zedge] = np.where(
        rng.random(zedge.sum()) < 0.5,
        np.broadcast_to(zlo, (K, k))[zedge],
        np.broadcast_to(zhi, (K, k))[zedge],
    )
    # correlate X with Z for some laws (worst cases are not independent ones)
    if rng.random() < 0.5:
        s = zs @ rng.standard_normal(k)
        order = np.argsort(s)
        xs = (
            np.sort(xs)[order.argsort()]
            if rng.random() < 0.5
            else np.sort(xs)[::-1][order.argsort()]
        )
    p = rng.dirichlet(np.full(K, rng.choice([0.2, 1.0, 5.0])))
    return xs, zs, p, zlo, zhi


def to_boundary(xs, zs, p, m, sign, a, b):
    """Mix in an atom so that E X = m exactly, keeping E Z unchanged."""
    zeta = p @ zs
    mean = p @ xs
    edge = a if sign == 1 else b  # push the mean towards the null side
    if (mean - m) * sign > 0:
        # E X violates the null: mix with atom (edge, zeta), weight w
        w = (mean - m) / (mean - edge)
        xs = np.append(xs, edge)
        zs = np.vstack([zs, zeta])
        p = np.append(p * (1 - w), w)
    return xs, zs, p


def check_cv_factor(trials=20000, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    min_factor = np.inf
    for _ in range(trials):
        a, b = 0.0, 1.0
        k = int(rng.integers(1, 4))
        xs, zs, p, zlo, zhi = random_joint(rng, a, b, k, int(rng.integers(2, 7)))
        sign = int(rng.choice([1, -1]))
        m = float(rng.uniform(0.02, 0.98))
        xs, zs, p = to_boundary(xs, zs, p, m, sign, a, b)
        zeta_true = p @ zs
        eps = np.where(rng.random(k) < 0.5, 0.0, rng.uniform(0, 0.3, size=k))
        zeta_decl = zeta_true + rng.uniform(-1, 1, size=k) * eps
        scale = rng.choice([0.01, 1.0, 100.0])
        c = rng.standard_normal(k) * scale
        lo_cz, hi_cz = box_extremes(c, zlo, zhi, zeta_decl)
        lo, hi = a - hi_cz, b - lo_cz
        shift = float(np.abs(c) @ eps)
        proc = PredictableBetting(m, sign, gap=float(rng.uniform(0.001, 0.3)), a=a, b=b)
        ys = xs - (zs - zeta_decl) @ c
        assert np.all(ys >= lo - 1e-9) and np.all(ys <= hi + 1e-9)
        f = np.exp(np.array([proc.log_factors(y, lo, hi, shift) for y in ys]))  # (atoms, J)
        e = p @ f
        worst = max(worst, float(e.max()))
        min_factor = min(min_factor, float(f.min()))
    return worst, min_factor


def check_antithetic(trials=20000, seed=1):
    """E[(1 + lam u1)(1 + lam u2)] <= 1 for exchangeable pairs, E u = 0, Cov <= 0."""
    rng = np.random.default_rng(seed)
    worst_neg, worst_pos = 0.0, 0.0
    for _ in range(trials):
        K = int(rng.integers(2, 6))
        x = rng.uniform(0, 1, size=K)
        P = rng.dirichlet(np.ones(K * K)).reshape(K, K)
        P = (P + P.T) / 2  # exchangeable joint law
        marg = P.sum(axis=1)
        m = float(marg @ x)  # null boundary at the mean
        u = x - m
        cov = float(u @ P @ u)
        lam_cap = 1.0 / (m - 0.0)
        lam = lam_cap * rng.uniform(0.05, 1.0)
        f = np.outer(1 + lam * u, 1 + lam * u)
        e = float(np.sum(P * f))
        if cov <= 0:
            worst_neg = max(worst_neg, e)
        else:
            worst_pos = max(worst_pos, e)
    return worst_neg, worst_pos


def check_strata(trials=20000, seed=2):
    """Cycle over K equal strata: E[prod_s (1 + lam (X_s - m))] <= 1 if mean_s mu_s <= m."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        K = int(rng.integers(2, 6))
        mus = rng.uniform(0, 1, size=K)
        m = float(mus.mean())  # boundary
        lam = rng.uniform(0.0, 1.0) / m  # any lam <= 1/(m - a), a = 0
        # E over independent within-stratum draws factorises into prod(1 + lam (mu_s - m))
        e = float(np.prod(1 + lam * (mus - m)))
        worst = max(worst, e)
    return worst


def check_monotone(trials=5000, seed=3):
    """The fixed-grid process is non-increasing in the null m (sign = +1)."""
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        gm = rng.uniform(0.1, 0.9)
        y = rng.uniform(0, 1, size=20)
        m1, m2 = sorted(rng.uniform(0.05, 0.95, size=2))
        p1 = PredictableBetting(m1, 1, 0.05, 0.0, 1.0, grid_m=gm)
        p2 = PredictableBetting(m2, 1, 0.05, 0.0, 1.0, grid_m=gm)
        for v in y:
            p1.update(v, 0.0, 1.0)
            p2.update(v, 0.0, 1.0)
            if not np.all(p2.logW <= p1.logW + 1e-12):
                bad += 1
                break
    return bad


def main():
    worst, fmin = check_cv_factor()
    print(
        f"1. CV betting factor: max_j E[factor_j] = {worst:.15f} (<= 1), min factor = {fmin:.3g} (>= 0)"
    )
    assert worst <= 1 + TOL and fmin >= 0
    neg, pos = check_antithetic()
    print(
        f"2. antithetic per-member product: max E = {neg:.15f} when Cov <= 0;"
        f" {pos:.4f} when Cov > 0 (invalid)"
    )
    assert neg <= 1 + TOL and pos > 1
    s = check_strata()
    print(f"3. stratified cycle product: max E = {s:.15f} (<= 1)")
    assert s <= 1 + TOL
    bad = check_monotone()
    print(f"4. monotonicity in the null: {bad} violations in 5000 random paths")
    assert bad == 0


if __name__ == "__main__":
    main()
