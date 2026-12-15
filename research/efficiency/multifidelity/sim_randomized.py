"""Randomized-truncation designs that plug into the framework unchanged.

Each replicate returns one unbiased estimate Z of E[f_L]; run_test (the
unmodified sequential engine) treats it as an ordinary sample.

* ``rg``: Rhee-Glynn coupled-sum over the checkpoints, horizon N with
  P(N >= k) chosen as in MLMC (p_k ~ sqrt(E[D_k^2] / C_k)), Z = sum_{k<=N}
  D_k / P(N >= k), D_0 = f_{l_0}, D_k = f_{l_k} - f_{l_{k-1}}.
* ``rand2``: two-level randomized, Z = f_l + (xi / pi) (f_L - f_l),
  xi ~ Bernoulli(pi): every replicate runs to l, a fraction pi continues.
* ``ppi``: as rand2 with f_l replaced by a prediction g(T_l) of f_L from
  the checkpoint metrics and loss-curve features seen by step l, refitted
  (ridge) on the replicates that ran to completion *before* the current one,
  and clipped to [f_l + c_lo, f_l + c_hi] (the declared correction range).
  E[Z | past] = E[f_L] whatever g is, so validity does not depend on the fit.

Declarations: bounds of Z derived from the declared correction range (or
from the bounds of f), or variance = (2 sd(Z))^2 measured on the bank (what
tune mode would store), mirroring the baseline's (2 sd)^2.

    uv run python research/efficiency/multifidelity/sim_randomized.py [--trials 40]
"""

from __future__ import annotations

import argparse

import numpy as np
from common import BANK, PROBLEMS, costs, metric, plan_for

from pytest_stochastic.runtime import run_test

DECL = {  # problem -> (level index, declared range of f_L - f_l)
    "moons_mlp": (0, (0.0, 0.25)),
    "linreg_sgd": (2, (-0.1, 0.0)),
    "metropolis_mean": (4, (-0.3, 0.3)),
}


class Sampler:
    """Stateful test function: one call = one replicate -> Z.  Tracks cost."""

    def __init__(self, name, variant, kind, pi=0.25, shift=0.0):
        self.M = metric(name, variant, shift)
        self.F = BANK[f"{name}/{variant}/feat"]
        self.C = costs(name)
        self.kind, self.pi = kind, pi
        self.k, (self.c_lo, self.c_hi) = DECL[name]
        self.a, self.b = PROBLEMS[name].claim["bounds"]
        Mh = metric(name, "healthy")
        D = np.column_stack([Mh[:, 0], np.diff(Mh, axis=1)])
        p = np.sqrt((D**2).mean(0) / self.C)
        self.surv = np.minimum(1.0, p / p[0])  # P(N >= k), non-increasing
        self.surv = np.minimum.accumulate(self.surv)
        self.reset()

    def reset(self):
        self.cost = 0.0
        self.X, self.y = [], []

    def features(self, i):
        k = self.k
        return np.concatenate([self.M[i, : k + 1], self.F[i, : k + 1].ravel()])

    def predict(self, i):
        f_l = self.M[i, self.k]
        if self.kind == "rand2" or len(self.y) < 5:
            g = f_l + (np.mean(self.y) if self.y else 0.5 * (self.c_lo + self.c_hi))
        else:
            X, y = np.array(self.X), np.array(self.y)  # y = f_L - f_l
            mu, sd = X.mean(0), X.std(0) + 1e-12
            Z = (X - mu) / sd
            w = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
            g = f_l + y.mean() + ((self.features(i) - mu) / sd) @ w
        return float(np.clip(g, f_l + self.c_lo, f_l + self.c_hi))

    def __call__(self, rng):
        i = rng.integers(len(self.M))
        if self.kind == "rg":
            n = int(np.sum(rng.random() < self.surv))  # N + 1 levels run
            self.cost += self.C[n - 1]
            D = np.concatenate([[self.M[i, 0]], np.diff(self.M[i])])
            return float(np.sum(D[:n] / self.surv[:n]))
        g = self.predict(i)
        self.cost += self.C[self.k]
        if rng.random() < self.pi:
            self.cost += self.C[-1] - self.C[self.k]
            d = self.M[i, -1] - self.M[i, self.k]
            if not self.c_lo - 1e-12 <= d <= self.c_hi + 1e-12:
                raise ValueError("declared correction range violated")
            self.X.append(self.features(i))
            self.y.append(d)
            return g + (self.M[i, -1] - g) / self.pi
        return g

    def z_bounds(self):
        if self.kind == "rg":
            Mh = self.M
            D = np.column_stack([Mh[:, 0], np.diff(Mh, axis=1)])
            w = self.b - self.a
            lo = self.a + np.sum(-w / self.surv[1:])
            hi = self.b + np.sum(w / self.surv[1:])
            return lo, hi
        w = self.c_hi - self.c_lo
        return (self.a + self.c_lo - w / self.pi, self.b + self.c_hi + w / self.pi)


def run(name, variant, kind, decl, trials, pi=0.25):
    prob = PROBLEMS[name]
    s = Sampler(name, variant, kind, pi)
    # sd of Z on healthy runs, for the variance declaration
    h = Sampler(name, "healthy", kind, pi)
    r = np.random.default_rng(1)
    z = [h(r) for _ in range(4000)]
    extra = {"bounds": s.z_bounds()}
    if decl == "var":
        extra["variance"] = (2 * np.std(z)) ** 2
    plan = plan_for(prob.claim, **extra)
    out = []
    for t in range(trials):
        s.reset()
        try:
            res = run_test(s, plan, seed=500 + t)
            out.append((res.n, s.cost, "pass" if res.passed else "fail"))
        except Exception:  # declared range violated
            out.append((np.nan, s.cost, "violation"))
    return out, np.std(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--problem", default=None)
    ap.add_argument("--header", action="store_true")
    args = ap.parse_args()
    if args.header:
        print(
            f"{'problem':16} {'variant':8} {'design':14} {'decl':6} {'sd(Z)':>7} {'replicates':>10} "
            f"{'cost':>9} {'pass':>5} {'viol':>5}"
        )
    for name in [args.problem] if args.problem else PROBLEMS:
        for variant in ("healthy", "broken"):
            for kind, pi in (("rg", None), ("rand2", 0.25), ("ppi", 0.25), ("ppi", 0.5)):
                for decl in ("bounds", "var"):
                    if kind == "rg" and decl == "bounds" and name != "moons_mlp":
                        continue  # Z's range is ~1/P(N=L) times the metric's: hopeless
                    out, sdz = run(name, variant, kind, decl, args.trials, pi or 0.25)
                    lab = kind if pi is None else f"{kind} pi={pi}"
                    ns = [o[0] for o in out if o[2] != "violation"]
                    print(
                        f"{name:16} {variant:8} {lab:14} {decl:6} {sdz:7.3f} "
                        f"{(np.mean(ns) if ns else np.nan):10.1f} "
                        f"{np.mean([o[1] for o in out]):9.0f} "
                        f"{np.mean([o[2] == 'pass' for o in out]):5.2f} "
                        f"{np.mean([o[2] == 'violation' for o in out]):5.2f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
