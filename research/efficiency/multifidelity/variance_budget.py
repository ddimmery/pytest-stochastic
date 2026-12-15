"""Assumption-free efficiency ceiling of multi-fidelity estimators.

For each problem and variant, the work (cost x variance, per unit of
precision) of the best estimator of E[f_L] of each kind, relative to plain
Monte Carlo on full runs (work = C_L Var f_L).  A ratio of 0.1 means the
design needs 10x less compute for the same standard error.  These are
*oracle* numbers: allocations use the true level variances, which a real
test must estimate or declare, so they bound what any test built on the
estimator can gain in the variance-limited regime.

* two-level MLMC at checkpoint l: independent coarse replicates (f_l, cost
  C_l) and coupled full replicates (f_L - f_l, cost C_L);
* control variate: coupled full runs reuse their own f_l plus extra cheap
  truncated replicates, optimal coefficient and allocation;
* learned proxy (PPI): as the control variate, with f_l replaced by a ridge
  prediction of f_L from all checkpoint metrics and loss-curve features
  observable at l (out-of-sample R^2 by 2-fold cross-fitting);
* best multilevel MLMC over every subset of checkpoints;
* Rhee-Glynn single-term and coupled-sum randomized truncation over the
  checkpoints, with the horizon distribution optimised numerically.

    uv run python research/efficiency/multifidelity/variance_budget.py
"""

from __future__ import annotations

import itertools

import numpy as np
from bank import load
from scipy.optimize import minimize

NAMES = ("moons_mlp", "linreg_sgd", "metropolis_mean")


def cv_work(rho2, c_ratio):
    """min over allocation of cost x variance (relative to plain) for the
    control-variate estimator with extra coarse replicates of relative cost c."""
    best = 1.0  # no extra coarse replicates: plain MC
    for r in np.geomspace(1e-3, 1e4, 400):  # r = n_extra / n_full
        var = (1 - rho2) + rho2 / (1 + r)
        best = min(best, (1 + r * c_ratio) * var)
    return best


def ppi_r2(M, F, k, rng):
    """Out-of-sample R^2 of a ridge prediction of f_L from what level k sees."""
    X = np.column_stack([M[:, : k + 1], F[:, : k + 1].reshape(len(M), -1)])
    y = M[:, -1]
    idx = rng.permutation(len(y))
    halves = np.array_split(idx, 2)
    pred = np.empty_like(y)
    for a, b in ((0, 1), (1, 0)):
        tr, te = halves[a], halves[b]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Z = (X[tr] - mu) / sd
        A = Z.T @ Z + 1.0 * np.eye(Z.shape[1])
        w = np.linalg.solve(A, Z.T @ (y[tr] - y[tr].mean()))
        pred[te] = y[tr].mean() + ((X[te] - mu) / sd) @ w
    return max(0.0, 1 - np.mean((y - pred) ** 2) / y.var())


def rg_work(D, C, single):
    """Optimal Rhee-Glynn work relative to plain MC.  D: per-level differences
    (n x K, D[:,0] = f_0), C: cost of a replicate truncated at level k."""
    K = D.shape[1]
    mu = D.sum(1).mean()
    plain = D.sum(1).var() * C[-1]

    def work(theta):
        p = np.exp(theta - theta.max())
        p /= p.sum()  # P(N = k)
        surv = p[::-1].cumsum()[::-1]  # P(N >= k)
        if single:
            m2 = np.sum((D**2).mean(0) / p)
        else:
            m2 = 0.0
            for n in range(K):
                z = (D[:, : n + 1] / surv[: n + 1]).sum(1)
                m2 += p[n] * np.mean(z**2)
        return (m2 - mu**2) * np.sum(p * C)

    best = np.inf
    for start in (np.zeros(K), np.linspace(0, 2, K), np.linspace(2, 0, K)):
        r = minimize(work, start, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6))
        best = min(best, r.fun)
    return best / plain


def main():
    B = load()
    rng = np.random.default_rng(0)
    print("work relative to plain MC on full runs (smaller is better; gain = 1/ratio)\n")
    for name in NAMES:
        C = B[f"{name}/cost"].astype(float)
        CL = C[-1]
        for v in ("healthy", "broken"):
            M, F = B[f"{name}/{v}/metric"], B[f"{name}/{v}/feat"]
            f = M[:, -1]
            VL = f.var()
            print(f"{name} {v}: sd(f_L) = {np.sqrt(VL):.4f}, C_L = {CL:.0f}")
            print(
                f"  {'level':>6} {'C_l/C_L':>8} {'rho':>6} {'2-lvl MLMC':>11} {'ctrl var':>9} {'PPI R2':>7} {'PPI':>6}"
            )
            for k in range(M.shape[1] - 1):
                V0, Vd = M[:, k].var(), (f - M[:, k]).var()
                mlmc = (np.sqrt(V0 * C[k]) + np.sqrt(Vd * CL)) ** 2 / (VL * CL)
                rho = np.corrcoef(M[:, k], f)[0, 1]
                cv = cv_work(rho**2, C[k] / CL)
                r2 = ppi_r2(M, F, k, rng)
                ppi = cv_work(r2, C[k] / CL)
                print(
                    f"  {k:6d} {C[k] / CL:8.3f} {rho:6.2f} {mlmc:11.3f} {cv:9.3f} {r2:7.2f} {ppi:6.3f}"
                )
            best = (np.inf, None)
            K = M.shape[1]
            for r in range(1, K):
                for sub in itertools.combinations(range(K - 1), r):
                    lv = list(sub) + [K - 1]
                    V = [M[:, lv[0]].var()] + [
                        (M[:, b] - M[:, a]).var() for a, b in zip(lv, lv[1:])
                    ]
                    w = sum(np.sqrt(V[i] * C[lv[i]]) for i in range(len(lv))) ** 2 / (VL * CL)
                    best = min(best, (w, tuple(lv)))
            D = np.column_stack([M[:, 0], np.diff(M, axis=1)])
            print(
                f"  best multilevel {best[0]:.3f} at levels {best[1]};"
                f" Rhee-Glynn single-term {rg_work(D, C, True):.3f},"
                f" coupled-sum {rg_work(D, C, False):.3f}\n"
            )


if __name__ == "__main__":
    main()
