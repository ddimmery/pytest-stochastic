"""Simulated end-to-end error rates at budgets large enough to measure.

1. CV betting with a predictable coefficient (this thread's engine, mixture
   of c = 0 and c = c_hat), miss_prob = failure_prob = 0.1, data drawn
   uniformly from finite tables whose means sit *exactly* on the hypothesis
   boundary (so the truth is known exactly):
   a. smooth law, corr(X, Z) = 0.95, variance-limited claim;
   b. adversarial two-point X = 1{Z > q} (corr ~ 0.87).
   Reported: P(verdict wrong) and P(the e-process ever crosses) -- Ville
   bounds the latter by the budget even without the tolerance rule.
2. Regression through a cached reference: mu_ref known only through a
   betting CI from N_ref runs whose seeds are *reused* by the new test (so
   the CI and the new data are dependent); the new code's mean sits on the
   BAD boundary.  Budget: beta = 0.05 for the test + delta_ref = 0.05 for the
   CI.
3. Two ways to get it wrong (expected to FAIL validity, shown on purpose):
   a. a "control variate" whose mean is a property of the *target* (the
      MCMC chain's fraction of time right of 0.5, stationary mean 0.5)
      rather than of the random inputs: the broken sampler passes;
   b. a residual variance declared from healthy profiling but violated by
      the bad code: CRN-paired D with mean on the BAD boundary and spread
      10x the declaration.

    uv run python research/efficiency/variance_reduction/error_rates.py [--trials 400]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from anytime import CVSequentialTest, CVSpec, PredictableBetting, config_from_claim
from common import load_pool, plan_for, run_framework, trial_order
from pairing import betting_ci
from vr_problems import VR

from pytest_stochastic.sequential import OneSidedEProcess

S3 = math.sqrt(3)


def crossing_test(config, alpha, beta, spec, xs, zs, which):
    """Run the CV test; also report whether the relevant e-process ever crossed."""
    test = CVSequentialTest(config, alpha, beta, spec, "both")
    verdict = None
    crossed = False
    for i in range(len(xs)):
        d = test.update(float(xs[i]), np.asarray(zs[i], dtype=float))
        if which == "pass" and all(test.pass_done):
            crossed = True
        if which == "fail" and test.ok_rejected:
            crossed = True
        if d is not None:
            verdict = d
            break
    return verdict, crossed


def table_smooth(rng, mean_x, rows=200, rho=0.95, sigma=0.2):
    z = rng.uniform(-S3, S3, size=rows)
    w = rng.uniform(-S3, S3, size=rows)
    x = sigma * (rho * z + math.sqrt(1 - rho**2) * w)
    x = x - x.mean() + mean_x
    z = z - z.mean()
    assert x.min() >= 0 and x.max() <= 1
    return x, z


def table_two_point(mean_x, rows=100):
    z = np.linspace(-S3, S3, rows)
    k = int(round(mean_x * rows))
    x = (np.arange(rows) >= rows - k).astype(float)
    assert abs(x.mean() - mean_x) < 1e-12
    return x, z - z.mean()


def part1(trials):
    print("## 1. CV betting, predictable c, budgets 0.1 / 0.1, means exactly on the boundary")
    claims = {
        "smooth rho=0.95": dict(expected=0.49, atol=0.005),
        "two-point": dict(expected=0.52, atol=0.01),
    }
    for label, cl in claims.items():
        claim = dict(cl, bounds=(0.0, 1.0), side="greater", failure_prob=0.1, miss_prob=0.1)
        config = config_from_claim(claim)
        for which, mean_x in (("pass", cl["expected"] - 2 * cl["atol"]), ("fail", cl["expected"])):
            rng = np.random.default_rng(1)
            if label.startswith("smooth"):
                x, z = table_smooth(rng, mean_x)
            else:
                x, z = table_two_point(mean_x)
            # Z's mean is exactly 0 on the table; its box is the table's range
            spec = CVSpec(np.zeros(1), np.zeros(1), np.array([z.min()]), np.array([z.max()]))
            wrong, crossed, ns = 0, 0, []
            for t in range(trials):
                idx = np.random.default_rng([t, 99]).integers(0, len(x), size=4000)
                d, c = crossing_test(config, 0.1, 0.1, spec, x[idx], z[idx, None], which)
                wrong += d == which
                crossed += c
            print(
                f"  {label:16} mean on {'BAD' if which == 'pass' else 'OK '} boundary:"
                f" P(wrong verdict) = {wrong / trials:.3f}, P(e-process crossed) ="
                f" {crossed / trials:.3f}  (budget 0.1, corr {np.corrcoef(x, z)[0, 1]:.2f})",
                flush=True,
            )


def part2(trials):
    print("\n## 2. regression through a cached reference (reused seeds), BAD boundary")
    beta, delta_ref, n_ref = 0.05, 0.05, 300
    for noise_sd in (0.003, 0.0):
        wrong = {"bounds": 0, "variance": 0}
        above = 0
        for t in range(trials):
            rng = np.random.default_rng([t, 7])
            x_ref = np.clip(rng.normal(0.95, 0.017, size=n_ref), 0, 1)
            mu_ref = 0.95  # clip at 1 is > 2.9 sd away; its effect on the mean is < 1e-5
            L, _ = betting_ci(x_ref, 0.0, 1.0, delta_ref, grid_m={1: 0.93, -1: 0.97})
            above += L > mu_ref
            m_pass = 0.84 - L
            # new code on the same seeds: E X_new = 0.84 exactly (BAD boundary)
            noise = rng.normal(0.0, noise_sd, size=n_ref)
            x_new = x_ref - (mu_ref - 0.84) + noise
            d = x_new - x_ref
            e_b = PredictableBetting(m_pass, 1, 0.1, -1.0, 1.0, grid_m=-0.09)
            e_v = OneSidedEProcess(m_pass, 1, 0.1, {"variance": (2 * max(noise_sd, 0.003)) ** 2})
            thr = math.log(1 / beta)
            for v in d:
                if e_b.update(v, -1.0, 1.0) >= thr:
                    wrong["bounds"] += 1
                    break
            if np.max(e_v.update(d)) >= thr:
                wrong["variance"] += 1
        print(
            f"  sd(D) = {noise_sd}: P(L > mu_ref) = {above / trials:.3f};"
            + "; ".join(f" {k}: P(false pass) = {v / trials:.3f}" for k, v in wrong.items())
            + f" (budget beta + delta_ref = {beta + delta_ref})"
        )


def part3(trials):
    print("\n## 3a. invalid control variate (mean known only for the target, not the code)")
    pool = load_pool("metropolis_mean")
    claim = VR["metropolis_mean"].claim
    hx, hz = pool["healthy/final"][:40], pool["healthy/bad_cv_right_frac"][:40]
    c = np.polyfit(hz - 0.5, hx, 1)[0]
    sd_y = (hx - c * (hz - 0.5)).std(ddof=1)
    plan = plan_for(claim, variance=(2 * sd_y) ** 2, bounds=(-4 - c * 0.5, 5 + c * 0.5))
    for variant in ("healthy", "broken"):
        y = pool[f"{variant}/final"] - c * (pool[f"{variant}/bad_cv_right_frac"] - 0.5)
        res = [run_framework(y[trial_order(len(y), t, 4000)], plan) for t in range(trials // 10)]
        print(
            f"  {variant}: E Y = {y.mean():.3f} (E X = {pool[f'{variant}/final'].mean():.3f});"
            f" pass rate {np.mean([r[0] for r in res]):.2f}"
        )

    print("\n## 3b. residual variance declared from healthy profiling, violated by BAD code")
    claim = dict(
        expected=0.0,
        atol=0.01,
        side="two-sided",
        bounds=(-1.0, 1.0),
        failure_prob=0.1,
        miss_prob=0.1,
    )
    declared_sd = 0.0025
    plan = plan_for(claim, variance=(2 * declared_sd) ** 2)
    passes = 0
    for t in range(trials):
        rng = np.random.default_rng([t, 3])
        d = np.clip(rng.normal(-0.02, 10 * 2 * declared_sd, size=5000), -1, 1)
        passes += run_framework(d, plan)[0]
    print(
        f"  P(false pass) = {passes / trials:.3f} (budget 0.1): the guarantee needs the"
        f" declaration to hold for the bad code too"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    args = ap.parse_args()
    part1(args.trials)
    part2(args.trials)
    part3(args.trials)


if __name__ == "__main__":
    main()
