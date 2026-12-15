"""What gain to expect from a control variate, as a function of its correlation.

Synthetic replicate: X = mu + sigma (rho Z + sqrt(1 - rho^2) W), with Z and
W independent Uniform(-sqrt 3, sqrt 3) (unit variance, bounded, so the
declared boxes are honest and X stays inside [0, 1] without clipping).
Z is the control variate: known mean 0, box [-sqrt 3, sqrt 3].

Two regimes of the same bounded claim (side="greater", bounds (0, 1),
miss_prob 0.01, failure_prob 1e-8):

* RANGE-LIMITED, like every shared problem: mu = 0.95, sigma = 0.02,
  expected = 0.90, atol = 0.03 (the moons claim).
* VARIANCE-LIMITED: mu = 0.5, sigma = 0.2, expected = 0.49, atol = 0.005.

For each rho the script reports passing-run counts (mean over trials) for

* bounds only, plain betting (this thread's engine; equals the framework),
* bounds only, predictable-c control variate (mixture with plain), and the
  same with shrunk coefficients {0, c/4, c/2, c} in the mixture,
* bounds + declared variance via the unmodified framework: plain X with
  variance (2 sigma)^2 versus Y = X - c* Z with variance (2 sigma_Y)^2 and
  widened bounds (c* = rho sigma, as a tune step would estimate),

and the prediction n ~ ln(1/beta) / max_lam E log(1 + lam (Y - m)) of the
optimal constant bet (the growth-rate-optimal benchmark), for plain and CV.

    uv run python research/efficiency/variance_reduction/regime.py [--trials 30]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from anytime import CVSequentialTest, CVSpec, config_from_claim, run_stream
from common import plan_for, run_framework

S3 = math.sqrt(3.0)
REGIMES = {
    "range-limited": dict(mu=0.95, sigma=0.02, claim=dict(expected=0.90, atol=0.03)),
    "variance-limited": dict(mu=0.5, sigma=0.2, claim=dict(expected=0.49, atol=0.005)),
}
BASE = dict(bounds=(0.0, 1.0), side="greater", failure_prob=1e-8, miss_prob=1e-2)
RHOS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999)


def draw(rng, n, mu, sigma, rho):
    z = rng.uniform(-S3, S3, size=n)
    w = rng.uniform(-S3, S3, size=n)
    return mu + sigma * (rho * z + math.sqrt(1 - rho * rho) * w), z


def predicted_runs(y, lo, m, beta):
    """ln(1/beta) / best constant-bet growth rate for rejecting mean <= m."""
    cap = 1.0 / (m - lo)
    lams = cap * np.linspace(0.001, 1.0, 400)
    g = np.array([np.mean(np.log1p(lam * (y - m))) for lam in lams])
    best = g.max()
    return math.log(1 / beta) / best if best > 0 else math.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    args = ap.parse_args()
    for rname, r in REGIMES.items():
        claim = dict(BASE, **r["claim"])
        mu, sigma = r["mu"], r["sigma"]
        config = config_from_claim(claim)
        plan = plan_for(claim)
        beta, alpha = plan.beta_seq, plan.alpha_seq
        m_bad = claim["expected"] - 2 * claim["atol"]
        print(
            f"\n{rname}: mu={mu} sigma={sigma} claim {claim['expected']}+-{claim['atol']}"
            f" (BAD boundary {m_bad:.3f}; sigma^2 / (gap * r) ="
            f" {sigma**2 / ((mu - m_bad) * m_bad):.3g})"
        )
        print(
            f"{'rho':>6} {'pred plain':>10} {'pred cv':>8} {'bnd plain':>9} {'bnd cv':>7}"
            f" {'bnd shrink':>10} {'var plain':>9} {'var cv':>7}"
        )
        rng = np.random.default_rng(1)
        for rho in RHOS:
            big_x, big_z = draw(rng, 200_000, mu, sigma, rho)
            c_star = rho * sigma
            y = big_x - c_star * big_z
            pred_plain = predicted_runs(big_x, 0.0, m_bad, beta)
            pred_cv = predicted_runs(y, 0.0 - c_star * S3, m_bad, beta)
            res = {"bp": [], "bc": [], "bs": [], "vp": [], "vc": []}
            sd_y = sigma * math.sqrt(1 - rho * rho)
            plan_vp = plan_for(claim, variance=(2 * sigma) ** 2)
            ylo, yhi = 0.0 - c_star * S3, 1.0 + c_star * S3
            plan_vc = plan_for(claim, variance=max((2 * sd_y) ** 2, 1e-12), bounds=(ylo, yhi))
            spec = CVSpec(
                zeta=np.zeros(1), eps=np.zeros(1), zlo=np.array([-S3]), zhi=np.array([S3])
            )
            for t in range(args.trials):
                trng = np.random.default_rng([t, int(rho * 1000)])
                xs, zs = draw(trng, 20_000, mu, sigma, rho)
                d, n = run_stream(CVSequentialTest(config, alpha, beta, None), xs)
                res["bp"].append(n)
                d, n = run_stream(
                    CVSequentialTest(config, alpha, beta, spec, "both"), xs, zs[:, None]
                )
                res["bc"].append(n)
                d, n = run_stream(
                    CVSequentialTest(config, alpha, beta, spec, "shrink"), xs, zs[:, None]
                )
                res["bs"].append(n)
                res["vp"].append(run_framework(xs, plan_vp, seed=t)[1])
                res["vc"].append(run_framework(xs - c_star * zs, plan_vc, seed=t)[1])
            print(
                f"{rho:6.3f} {pred_plain:10.1f} {pred_cv:8.1f} {np.mean(res['bp']):9.1f}"
                f" {np.mean(res['bc']):7.1f} {np.mean(res['bs']):10.1f} {np.mean(res['vp']):9.1f} {np.mean(res['vc']):7.1f}"
            )


if __name__ == "__main__":
    main()
