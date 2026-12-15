"""Antithetic pairs, randomized QMC blocks, and common random numbers.

Part A -- blocks as replicates.  A "replicate" becomes a block of k runs on
coupled inputs (antithetic pair: k = 2; scrambled-Sobol block: k = 16) whose
members each have the correct marginal law, so the block mean is unbiased
for mu and independent blocks are i.i.d. replicates with the *same* range
as X.  Reported: correlation within pairs, and the variance-per-run ratio
k Var(block mean) / Var(X) (< 1 is a gain in the variance-limited regime),
then test runs (bounds only / bounds + declared variance) per problem.

Part B -- regression tests under common random numbers.  The claim is
relative: "the new code's mean is within delta of the reference's",
tested on D = X_new(U) - X_ref(U) (CRN) or on D = X_new(U) - X_ref(U')
(independent).  Bounds of D are (a - b, b - a).

Part C -- an absolute claim through an established reference: the
reference mean is known only through a confidence interval [L, U] at level
delta_ref from N_ref earlier runs whose per-seed outputs are cached; the
new code is run on the *same* seeds, so each replicate costs one run.

    uv run python research/efficiency/variance_reduction/pairing.py [--trials 20]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from anytime import PredictableBetting
from common import COST, load_pool, plan_for, run_framework, trial_order
from scipy.stats import norm, qmc
from vr_problems import VR, Metropolis, Moons

# ---------------------------------------------------------------------------
# Part A: antithetic and RQMC
# ---------------------------------------------------------------------------


def moons_from_uniforms(u, m: Moons):
    """Moons inputs from a vector of uniforms (same law as Moons.draw)."""
    n, h, nt = m.n_train, m.hidden, m.n_test
    i = 0

    def take(k):
        nonlocal i
        out = u[i : i + k]
        i += k
        return out

    def moons(nn):
        labels = (take(nn) < 0.5).astype(int)
        angle = np.pi * take(nn)
        x = np.where(labels == 0, np.cos(angle), 1.0 - np.cos(angle))
        y = np.where(labels == 0, np.sin(angle), 0.5 - np.sin(angle))
        noise = norm.ppf(take(2 * nn)).reshape(nn, 2)
        return np.stack([x, y], axis=1) + 0.15 * noise, labels

    x, labels = moons(n)
    w1 = norm.ppf(take(2 * h)).reshape(2, h)
    w2 = norm.ppf(take(h)) / np.sqrt(h)
    xt, lt = moons(nt)
    return dict(x=x, labels=labels, w1=w1, w2=w2, xt=xt, lt=lt)


def moons_dim(m: Moons):
    return 4 * m.n_train + 3 * m.hidden + 4 * m.n_test


def rqmc_block_ratio(name, k=16, reps=60, seed=0):
    """k * Var(mean of a scrambled-Sobol block of k runs) / Var(X), and Var(X)."""
    if name == "moons_mlp":
        m = Moons()
        dim = moons_dim(m)
        f = lambda u: m.final(moons_from_uniforms(u, m))  # noqa: E731
    else:
        p = Metropolis()
        dim = 2 * p.steps
        f = lambda u: p.final(dict(z=norm.ppf(u[: p.steps]), u=u[p.steps :]))  # noqa: E731
    block_means, iid = [], []
    rng = np.random.default_rng(seed)
    for r in range(reps):
        pts = qmc.Sobol(d=dim, scramble=True, rng=rng).random(k)
        pts = np.clip(pts, 1e-12, 1 - 1e-12)
        block_means.append(np.mean([f(pt) for pt in pts]))
        iid.extend(f(np.clip(rng.random(dim), 1e-12, 1 - 1e-12)) for _ in range(k // 4))
    var_x = np.var(iid, ddof=1)
    return k * np.var(block_means, ddof=1) / var_x, var_x


def metropolis_broken_pairs(n=400):
    p = Metropolis()
    x, xa = [], []
    for i in range(n):
        inp = p.draw(np.random.default_rng(i))
        x.append(p.final(inp, "broken"))
        xa.append(p.final(dict(inp, z=-inp["z"]), "broken"))
    return np.array(x), np.array(xa)


def part_a(trials):
    print("\n## A. antithetic pairs and RQMC blocks (healthy pools, first 400 seeds)")
    print(f"{'problem':16} {'pairing':20} {'corr':>6} {'var/run ratio':>13}")
    rows = {
        "moons_mlp": ["anti_init_sign", "anti_train_noise"],
        "linreg_sgd": ["anti_noise_sign", "anti_reverse_order"],
        "metropolis_mean": ["anti_prop_sign", "anti_uniform"],
    }
    for name, keys in rows.items():
        pool = load_pool(name)
        x = pool["healthy/final"][:400]
        for k in keys:
            xa = pool[f"healthy/{k}"]
            rho = np.corrcoef(x, xa)[0, 1]
            ratio = 2 * np.var((x + xa) / 2, ddof=1) / np.var(x, ddof=1)
            print(f"{name:16} {k:20} {rho:6.3f} {ratio:13.3f}")
    for name in ("moons_mlp", "metropolis_mean"):
        ratio, _ = rqmc_block_ratio(name)
        print(f"{name:16} {'scrambled Sobol k=16':20} {'':>6} {ratio:13.3f}", flush=True)

    # Test runs with antithetic-pair replicates for the MCMC (the one strong pairing)
    print("\nmetropolis_mean, replicate = antithetic pair (2 runs) vs single run")
    pool = load_pool("metropolis_mean")
    claim = VR["metropolis_mean"].claim
    hx, hxa = pool["healthy/final"][:400], pool["healthy/anti_prop_sign"]
    bx, bxa = metropolis_broken_pairs()
    pilot = 40
    sd_x = hx[:pilot].std(ddof=1)
    sd_p = ((hx[:pilot] + hxa[:pilot]) / 2).std(ddof=1)
    plans = {
        "single, bounds": (plan_for(claim), 1, False),
        "pair, bounds": (plan_for(claim), 2, True),
        "single, var (2sd)^2": (plan_for(claim, variance=(2 * sd_x) ** 2), 1, False),
        "pair, var (2sd)^2": (plan_for(claim, variance=(2 * sd_p) ** 2), 2, True),
    }
    print(
        f"{'replicate':22} {'variant':8} {'verdict':>8} {'replicates':>10} {'runs':>7} {'work':>9}"
    )
    for label, (plan, k, paired) in plans.items():
        for variant, (x, xa) in (("healthy", (hx, hxa)), ("broken", (bx, bxa))):
            stream = (x + xa) / 2 if paired else x
            ns, ok = [], []
            for t in range(trials):
                idx = trial_order(len(stream), t, 6000)
                d, n = run_framework(stream[idx], plan)
                ns.append(n)
                ok.append(d if variant == "healthy" else not d)
            runs = k * np.mean(ns)
            print(
                f"{label:22} {variant:8} {100 * np.mean(ok):7.0f}% {np.mean(ns):10.1f}"
                f" {runs:7.1f} {runs * COST['metropolis_mean']:9.0f}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Part B: regression tests under CRN
# ---------------------------------------------------------------------------

REGRESSION = {
    # problem: (new-code column, delta, side, tight range declared on D)
    "moons_mlp": ("crn_lr045", 0.01, "two-sided"),
    "linreg_sgd": ("crn_lr0018", 0.001, "two-sided"),
    "metropolis_mean": ("crn_step14", 0.05, "two-sided"),
}


def part_b(trials):
    print(
        "\n## B. regression claims |E X_new - E X_ref| <= delta under CRN (400 seeds,"
        " resampled with replacement past 400)"
    )
    print(
        f"{'problem':16} {'new code':11} {'sd X':>8} {'sd D indep':>10} {'sd D CRN':>9}"
        f" {'E D':>9} {'var ratio':>9}"
    )
    for name, (col, delta, side) in REGRESSION.items():
        pool = load_pool(name)
        a, b = VR[name].claim["bounds"]
        ref = pool["healthy/final"][:400]
        rng = np.random.default_rng(5)
        for new_col in (col, "crn_broken"):
            new = pool[f"healthy/{new_col}"]
            d_crn = new - ref
            d_ind = new - ref[rng.permutation(400)]
            print(
                f"{name:16} {new_col:11} {new.std():8.4g} {d_ind.std():10.4g} {d_crn.std():9.4g}"
                f" {d_crn.mean():9.4g} {d_ind.var() / d_crn.var():9.1f}"
            )
        claim = dict(
            expected=0.0,
            atol=delta,
            side=side,
            bounds=(a - b, b - a),
            failure_prob=1e-8,
            miss_prob=1e-2,
        )
        print(
            f"  claim: |E D| <= {delta} (BAD: |E D| >= {2 * delta}); bounds of D ({a - b}, {b - a})"
        )
        print(
            f"  {'method':26} {'new code':11} {'verdict':>7} {'pairs':>7} {'runs (cached ref)':>17}"
            f" {'runs (fresh ref)':>16}"
        )
        pilot = 40
        for new_col in (col, "crn_broken"):
            new = pool[f"healthy/{new_col}"]
            perm = np.random.default_rng(6).permutation(400)
            d_crn = new - ref
            d_ind = new - ref[perm]
            sd_ind = (pool[f"healthy/{col}"] - ref[perm])[:pilot].std(ddof=1)
            sd_crn = (pool[f"healthy/{col}"] - ref)[:pilot].std(ddof=1)
            tight = 3 * np.abs(pool[f"healthy/{col}"] - ref)[:pilot].max()
            methods = {
                "independent, bounds": (d_ind, plan_for(claim), False),
                "CRN, bounds": (d_crn, plan_for(claim), True),
                "independent, var (2sd)^2": (
                    d_ind,
                    plan_for(claim, variance=(2 * sd_ind) ** 2),
                    False,
                ),
                "CRN, var (2sd)^2": (d_crn, plan_for(claim, variance=(2 * sd_crn) ** 2), True),
                f"CRN, range +-{tight:.2g} (decl.)": (
                    d_crn,
                    plan_for(claim, bounds=(-tight, tight)),
                    True,
                ),
            }
            for label, (stream, plan, crn) in methods.items():
                ns, ok = [], []
                for t in range(trials):
                    idx = trial_order(len(stream), t, 20000)
                    try:
                        d, n = run_framework(stream[idx], plan)
                    except Exception:  # declared range violated -> the test errors
                        d, n = "error", np.nan
                    ns.append(n)
                    ok.append(d is True if new_col == col else d is not True)
                pairs = np.nanmean(ns) if not all(np.isnan(ns)) else float("nan")
                cached = pairs if crn else float("nan")
                print(
                    f"  {label:26} {new_col:11} {100 * np.mean(ok):6.0f}% {pairs:7.1f}"
                    f" {cached:17.1f} {2 * pairs:16.1f}",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# Part C: absolute claim through a cached, established reference
# ---------------------------------------------------------------------------


def betting_ci(x, a, b, delta, grid_m):
    """Fixed-n two-sided CI for the mean from fixed-grid betting e-processes.

    Each endpoint inverts an e-process that is valid at any time (Ville), so
    the interval holds at the given n.  Returns (L, U) with
    P(mu < L) <= delta / 2 and P(mu > U) <= delta / 2.
    """
    thr = math.log(2 / delta)

    def reject(m, sign):
        p = PredictableBetting(m, sign, 0.01, a, b, grid_m=grid_m[sign])
        for v in x:
            p.update(v, a, b)
        return p.value >= thr

    lo, hi = a + 1e-9, float(np.mean(x))
    for _ in range(50):  # largest m with "mu <= m" rejected
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if reject(mid, 1) else (lo, mid)
    L = lo
    lo, hi = float(np.mean(x)), b - 1e-9
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if reject(mid, -1) else (mid, hi)
    return L, hi


def part_c(trials):
    print("\n## C. absolute claim E X_new >= 0.90 (moons) through a cached reference")
    from pytest_stochastic.sequential import OneSidedEProcess

    pool = load_pool("moons_mlp")
    ref_all = pool["healthy/final"]  # 2000 reference runs: the cached establishment run
    beta, alpha = 1e-2, 1e-8
    delta_ref = beta / 10
    L, U = betting_ci(ref_all, 0.0, 1.0, delta_ref, grid_m={1: 0.93, -1: 0.96})
    print(
        f"  reference: N_ref = {len(ref_all)} runs, mean {ref_all.mean():.4f},"
        f" {100 * (1 - delta_ref):.1f}% CI [{L:.4f}, {U:.4f}]"
    )
    # BAD: E X_new <= 0.84  ->  E D <= 0.84 - mu_ref <= 0.84 - L.  OK side analogous.
    m_pass = 0.84 - L
    print(f"  pass: reject E D <= {m_pass:.4f} at miss budget {beta - delta_ref:.3g}")
    ref = ref_all[:400]
    for new_col in ("crn_lr045", "crn_float32", "crn_broken"):
        new = pool[f"healthy/{new_col}"]
        d = new - ref
        sd = d[:40].std(ddof=1)
        results = {}
        for label, props in (
            ("bounds (-1, 1)", {"bounds": (-1.0, 1.0)}),
            ("variance (2 sd_D)^2", {"variance": max((2 * sd) ** 2, 1e-10)}),
        ):
            ns, passes = [], []
            for t in range(trials):
                idx = trial_order(400, t, 5000)
                # the null's grid is fixed (does not depend on L): monotone in L
                if "bounds" in props:
                    e = PredictableBetting(m_pass, 1, 0.1, -1.0, 1.0, grid_m=-0.09)
                    upd = lambda v, e=e: e.update(v, -1.0, 1.0)  # noqa: E731
                else:
                    e = OneSidedEProcess(m_pass, 1, 0.1, props)
                    upd = lambda v, e=e: float(e.update(np.array([v]))[-1])  # noqa: E731
                n_used, passed = len(idx), False
                for i, j in enumerate(idx):
                    if upd(d[j]) >= math.log(1 / (beta - delta_ref)):
                        n_used, passed = i + 1, True
                        break
                    if i >= 2000:
                        n_used = i + 1
                        break
                ns.append(n_used)
                passes.append(passed)
            results[label] = (np.mean(ns), np.mean(passes))
        txt = "; ".join(
            f"{k}: pass {100 * p:.0f}% after {n:.1f} runs" for k, (n, p) in results.items()
        )
        print(f"  new = {new_col:11} sd_D = {sd:.4f}  {txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    part_a(args.trials)
    part_b(args.trials)
    part_c(args.trials)


if __name__ == "__main__":
    main()
