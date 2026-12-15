"""Control variates and Rao-Blackwellisation on the shared problems.

Replicates are drawn without replacement from the pools of ``collect.py``
(2000 independent replicates per problem and variant; one trial = one fresh
random order of the pool), so a trial behaves like a live run with fresh
seeds.  For every problem / variant / method: mean replicates to a verdict,
verdict rate, and work units (procedure steps, counting the control
variates' own cost).

Methods
-------
framework      unmodified ``run_test`` on X, bounds only (the baseline)
engine plain   this thread's engine with c = 0 (must agree with the above)
cv given       predictable-c control variates from problems.py's ``aux``
cv all         ... plus this thread's stronger input functions
                 (moons: reference-net accuracy on the test / training set;
                  linreg: linearised-SGD surrogate)
rb             (MCMC) the Rao-Blackwellised chain average, framework, bounds
var X          framework, bounds + variance (2 sd_X)^2 from a 40-run pilot
var cv         framework on Y = X - c.(Z - zeta), c fitted on the same pilot,
               bounds widened to Y's range, variance (2 sd_Y)^2
var rb         (MCMC) framework on the RB average with variance (2 sd_RB)^2

    uv run python research/efficiency/variance_reduction/gains.py [--trials 20]
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
from anytime import CVSequentialTest, CVSpec, config_from_claim, run_stream
from collect import CV_BOUNDS
from common import COST, load_pool, plan_for, run_framework, trial_order
from vr_problems import VR, LinReg, Moons

GIVEN = {
    "moons_mlp": ["cv_label_frac", "cv_w1_sq", "cv_w2_sq", "cv_test_label_frac"],
    "linreg_sgd": ["cv_noise_sq_mean", "cv_x_sq_mean"],
    "metropolis_mean": ["cv_prop_mean"],
}
NEW = {
    "moons_mlp": ["cv_ref_test_acc", "cv_ref_train_acc"],
    "linreg_sgd": ["cv_surrogate"],
    "metropolis_mean": ["cv_log_u"],
}
PILOT = 40
REF_POINTS = 10_000_000  # moons reference accuracy: off-line Monte Carlo size


def cv_cost(name):
    """Extra work per replicate for the 'all' control variates, in procedure steps.

    Measured as (time of the CV computation) / (time of one procedure step).
    """
    rng = np.random.default_rng(0)
    if name == "moons_mlp":
        m = Moons()
        inp = m.draw(rng)
        t0 = time.perf_counter()
        for _ in range(5):
            w = m.train(inp)
        step = (time.perf_counter() - t0) / (5 * m.steps)
        t0 = time.perf_counter()
        for _ in range(50):
            m.accuracy(w, inp["xt"], inp["lt"])
            m.accuracy(w, inp["x"], inp["labels"])
        return (time.perf_counter() - t0) / 50 / step
    if name == "linreg_sgd":
        p = LinReg()
        inp = p.draw(rng)
        t0 = time.perf_counter()
        for _ in range(5):
            p.final(inp)
        step = (time.perf_counter() - t0) / (5 * p.steps)
        t0 = time.perf_counter()
        for _ in range(50):
            p.surrogate(inp)
        return (time.perf_counter() - t0) / 50 / step
    return 0.0


def spec_for(pool, keys, alpha):
    zeta, eps = [], []
    delta = 0.0
    for k in keys:
        mu, _ = pool[f"mean/{k}"]
        e = 0.0
        if k.startswith("cv_ref_"):
            # mean estimated off-line from REF_POINTS fresh points: Hoeffding
            # radius at a confidence charged to the error budgets.
            delta = alpha / 100
            e = math.sqrt(math.log(2 / delta) / (2 * REF_POINTS))
        zeta.append(mu)
        eps.append(e)
    zlo = np.array([CV_BOUNDS[k][0] for k in keys])
    zhi = np.array([CV_BOUNDS[k][1] for k in keys])
    return CVSpec(np.array(zeta), np.array(eps), zlo, zhi, delta=delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    print(
        f"{'problem':16} {'variant':8} {'method':13} {'verdict':>8} {'runs':>7} {'work/run':>8}"
        f" {'work':>9}"
    )
    for name in ("moons_mlp", "linreg_sgd", "metropolis_mean"):
        pool = load_pool(name)
        claim = VR[name].claim
        config = config_from_claim(claim)
        plan = plan_for(claim)
        alpha, beta = plan.alpha_seq, plan.beta_seq
        extra_cost = cv_cost(name)
        all_keys = GIVEN[name] + NEW[name]
        # pilot for the variance declarations and the fixed CV coefficient
        hx = pool["healthy/final"][:PILOT]
        hz = np.stack([pool[f"healthy/{k}"][:PILOT] for k in all_keys], axis=1)
        zeta_all = np.array([pool[f"mean/{k}"][0] for k in all_keys])
        zc = hz - zeta_all
        c_fix = np.linalg.lstsq(zc - zc.mean(0), hx - hx.mean(), rcond=None)[0]
        sd_x = hx.std(ddof=1)
        sd_y = (hx - zc @ c_fix).std(ddof=1)
        zlo = np.array([CV_BOUNDS[k][0] for k in all_keys])
        zhi = np.array([CV_BOUNDS[k][1] for k in all_keys])
        lo_t, hi_t = c_fix * (zlo - zeta_all), c_fix * (zhi - zeta_all)
        a, b = claim["bounds"]
        y_bounds = (a - np.maximum(lo_t, hi_t).sum(), b - np.minimum(lo_t, hi_t).sum())
        plan_vx = plan_for(claim, variance=(2 * sd_x) ** 2)
        plan_vy = plan_for(claim, variance=(2 * sd_y) ** 2, bounds=y_bounds)
        if name == "metropolis_mean":
            sd_rb = pool["healthy/alt_rb"][:PILOT].std(ddof=1)
            plan_vrb = plan_for(claim, variance=(2 * sd_rb) ** 2)
        print(
            f"# {name}: pilot sd_X={sd_x:.4g} sd_Y={sd_y:.4g} (all CVs, fixed c), "
            f"Y bounds=({y_bounds[0]:.3f}, {y_bounds[1]:.3f}); CV cost {extra_cost:.1f} steps/run"
        )
        for variant in ("healthy", "broken"):
            x = pool[f"{variant}/final"]
            n_pool = len(x)
            zg = np.stack([pool[f"{variant}/{k}"] for k in GIVEN[name]], axis=1)
            za = np.stack([pool[f"{variant}/{k}"] for k in all_keys], axis=1)
            spec_g = spec_for(pool, GIVEN[name], alpha)
            spec_a = spec_for(pool, all_keys, alpha)
            methods = {
                "framework": lambda idx: run_framework(x[idx], plan, seed=0),
                "engine plain": lambda idx: run_stream(
                    CVSequentialTest(config, alpha, beta, None), x[idx]
                ),
                "cv given": lambda idx: run_stream(
                    CVSequentialTest(config, alpha, beta, spec_g, "both"), x[idx], zg[idx]
                ),
                "cv all": lambda idx: run_stream(
                    CVSequentialTest(config, alpha, beta, spec_a, "both"), x[idx], za[idx]
                ),
                "var X": lambda idx: run_framework(x[idx], plan_vx, seed=0),
                "var cv": lambda idx: run_framework(
                    x[idx] - (za[idx] - zeta_all) @ c_fix, plan_vy, seed=0
                ),
            }
            if name == "metropolis_mean":
                rb = pool[f"{variant}/alt_rb"]
                methods["rb"] = lambda idx: run_framework(rb[idx], plan, seed=0)
                methods["var rb"] = lambda idx: run_framework(rb[idx], plan_vrb, seed=0)
            for mname, fn in methods.items():
                ns, verdicts = [], []
                for t in range(args.trials):
                    idx = trial_order(n_pool, t, 6000)
                    d, n = fn(idx)
                    verdicts.append(d in (True, "pass"))
                    ns.append(n)
                per = COST[name] + (extra_cost if mname in ("cv all", "var cv") else 0.0)
                rate = np.mean(verdicts) if variant == "healthy" else 1 - np.mean(verdicts)
                label = "pass" if variant == "healthy" else "fail"
                print(
                    f"{name:16} {variant:8} {mname:13} {label} {100 * rate:3.0f}% "
                    f"{np.mean(ns):7.1f} {per:8.0f} {per * np.mean(ns):9.0f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
