"""How much of the run-to-run variance each group of random inputs explains.

Every scheme of this thread -- control variates in functions of some inputs
U_S, stratification on U_S, antithetic or quasi-Monte Carlo sampling of U_S,
conditioning (Rao-Blackwellisation) on the *other* inputs -- can at best
remove the part of Var(X) that U_S explains on its own:

    best CV / stratification on U_S :  residual  E[Var(X | U_S)]
    = Var(X) * (1 - S_S),   S_S = Var(E[X | U_S]) / Var(X)   (first-order Sobol index)

So 1 / (1 - S_S) is the largest variance-reduction factor any scheme acting
on U_S alone can buy.  Estimated here by nested sampling: M outer draws of
U_S, K inner draws of the remaining inputs each, and the unbiased ANOVA
estimate  Var(E[X|U_S]) = Var_m(mean_k X_mk) - mean_m Var_k(X_mk) / K.

    uv run python research/efficiency/variance_reduction/decompose.py [--outer 40 --inner 5]
"""

from __future__ import annotations

import argparse

import numpy as np
from vr_problems import VR

GROUPS = {
    "moons_mlp": {
        "training data": ("x", "labels"),
        "initial weights": ("w1", "w2"),
        "test set": ("xt", "lt"),
    },
    "linreg_sgd": {"features x_t": ("x",), "label noise eps_t": ("eps",)},
    "metropolis_mean": {"proposal normals": ("z",), "accept uniforms": ("u",)},
}


def first_order(prob, keys, outer, inner, variant, seed):
    rng = np.random.default_rng(seed)
    table = np.empty((outer, inner))
    for m in range(outer):
        fixed = prob.draw(rng)
        for k in range(inner):
            other = prob.draw(rng)
            inp = {name: (fixed[name] if name in keys else other[name]) for name in fixed}
            table[m, k] = prob.final(inp, variant)
    total = table.var(ddof=1)  # (approximately) Var(X): pooled over all draws
    between = table.mean(axis=1).var(ddof=1) - table.var(axis=1, ddof=1).mean() / inner
    # Standard error of the fraction from a jackknife over outer draws.
    jk = []
    for m in range(outer):
        t = np.delete(table, m, axis=0)
        b = t.mean(axis=1).var(ddof=1) - t.var(axis=1, ddof=1).mean() / inner
        jk.append(b / t.var(ddof=1))
    jk = np.array(jk)
    se = np.sqrt((outer - 1) / outer * np.sum((jk - jk.mean()) ** 2))
    return between / total, se, np.sqrt(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=40)
    ap.add_argument("--inner", type=int, default=5)
    args = ap.parse_args()
    print(
        f"{'problem':16} {'variant':8} {'input group':18} {'S (first order)':>16} "
        f"{'max VR factor':>13}"
    )
    for name, groups in GROUPS.items():
        prob = VR[name]
        for variant in ("healthy", "broken"):
            for gi, (gname, keys) in enumerate(groups.items()):
                s, se, sd = first_order(prob, keys, args.outer, args.inner, variant, seed=gi)
                vr = 1 / max(1e-9, 1 - s)
                print(
                    f"{name:16} {variant:8} {gname:18} {s:9.2f} +- {se:4.2f} {vr:13.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
