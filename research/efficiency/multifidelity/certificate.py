"""When truncated runs can replace full ones *validly*: a computable bound on
the remaining change.

An iterative solver often knows how far it still is from where it will
end.  Here: full-batch gradient descent on a fresh ridge-regression dataset
(d = 20, n = 100) for a generous fixed budget of L = 2560 steps; the metric
is the relative parameter error min(1, |w_L - w*|^2 / |w*|^2).  At any step
l, strong convexity gives |w_l - w_hat| <= |grad F(w_l)| / mu, and gradient
descent with step 1/L_smooth never moves away from w_hat, so
|w_L - w_l| <= 2 |grad F(w_l)| / mu =: r_l, hence

    sqrt(f_L) in [sqrt(f_l) - r_l / |w*|, sqrt(f_l) + r_l / |w*|].

Each replicate runs only until this certified interval [lo, hi] for f_L is
narrower than ``width`` (checkpoints double from 5 steps), and the test uses
hi as the sample for rejecting "E f_L >= m" (E hi >= E f_L) and lo for
rejecting "E f_L <= m".  Nothing statistical is assumed beyond the
existing framework's: the interval is a deterministic fact, checked by
construction (and verified against full runs below).

``broken`` halves the labels (a preprocessing bug): relative error ~0.25.

    uv run python research/efficiency/multifidelity/certificate.py [--trials 40]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from common import plan_for
from mf import make_config

from pytest_stochastic.runtime import run_test
from pytest_stochastic.sequential import (
    OneSidedEProcess,
    bad_regions,
    ok_nulls,
    passes_tolerance_rule,
)

D, N, RHO, NOISE, HORIZON = 20, 100, 0.05, 1.0, 2560
W_STAR = np.linspace(-1.0, 1.0, D)
NORM = float(W_STAR @ W_STAR)
CLAIM = dict(
    expected=0.06, atol=0.02, bounds=(0.0, 1.0), side="less", failure_prob=1e-8, miss_prob=1e-2
)


def replicate(rng, variant="healthy", width=None):
    """One replicate.  Returns (lo, hi, f_L or None, cost).  With width=None
    it runs to the horizon (lo = hi = f_L)."""
    x = rng.standard_normal((N, D))
    y = x @ W_STAR + NOISE * rng.standard_normal(N)
    if variant == "broken":
        y = 0.5 * y
    gram = x.T @ x / N
    ev = np.linalg.eigvalsh(gram)
    mu, lsm = ev[0] + RHO, ev[-1] + RHO
    xty = x.T @ y / N
    w = np.zeros(D)
    cost, step, next_ck = 0.0, 0, 5
    while True:
        w = w - (gram @ w - xty + RHO * w) / lsm
        step += 1
        cost += 1.0
        if step == next_ck or step == HORIZON:
            cost += 1.0  # evaluating metric + certificate ~ one step
            s = math.sqrt(float((w - W_STAR) @ (w - W_STAR)) / NORM)
            r = 2.0 * float(np.linalg.norm(gram @ w - xty + RHO * w)) / mu / math.sqrt(NORM)
            lo, hi = min(1.0, max(0.0, s - r) ** 2), min(1.0, (s + r) ** 2)
            if step == HORIZON:
                f = min(1.0, s * s)
                return f, f, f, cost
            if width is not None and hi - lo <= width:
                return lo, hi, None, cost
            next_ck = min(2 * next_ck, HORIZON)


class IntervalTest:
    """Sequential test from certified intervals [lo, hi] containing f_L.

    Rejecting "mean <= m" uses lo (E lo <= E f_L), rejecting "mean >= m" uses
    hi; pass needs the tolerance rule to hold for the running means of both
    lo and hi, fail needs it to fail for both.  Each e-process is a test
    supermartingale for its sample stream under the corresponding null for
    f_L, so the guarantees are those of SequentialTest."""

    def __init__(self, config):
        self.cfg = config
        mu0, tol = config.expected, config.tol
        self.passp = [
            (OneSidedEProcess(m, s, max(abs(mu0 - m), tol), dict(config.declared_properties)), s)
            for m, s in bad_regions(config)
        ]
        self.failp = []
        for (bad, sign), (ok, ok_sign) in zip(bad_regions(config), ok_nulls(config), strict=True):
            far = mu0 - sign * 2.0 * tol
            self.failp.append(
                (
                    OneSidedEProcess(
                        ok, ok_sign, max(abs(far - ok), tol), dict(config.declared_properties)
                    ),
                    ok_sign,
                )
            )
        self.tp = math.log(1 / config.miss_prob)
        self.tf = math.log(1 / config.failure_prob) + math.log(len(self.failp))
        self.done = [False] * len(self.passp)
        self.ok_rej = False
        self.slo = self.shi = 0.0
        self.n = 0

    def update(self, lo, hi):
        self.n += 1
        self.slo += lo
        self.shi += hi
        for i, (e, s) in enumerate(self.passp):
            e.update(np.array([lo if s == 1 else hi]))
            self.done[i] |= e.log_value >= self.tp
        vals = []
        for e, s in self.failp:
            e.update(np.array([lo if s == 1 else hi]))
            vals.append(e.log_value)
        self.ok_rej |= float(np.logaddexp.reduce(vals)) >= self.tf
        r_lo = bool(passes_tolerance_rule(self.slo / self.n, self.cfg))
        r_hi = bool(passes_tolerance_rule(self.shi / self.n, self.cfg))
        if all(self.done) and r_lo and r_hi:
            return "pass"
        if self.ok_rej and not r_lo and not r_hi:
            return "fail"
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    full = {v: [replicate(rng, v) for _ in range(200)] for v in ("healthy", "broken")}
    for v in full:
        f = np.array([r[2] for r in full[v]])
        print(f"{v}: E f_L = {f.mean():.4f}, sd {f.std():.4f}, full-run cost {full[v][0][3]:.0f}")
    # containment check: certified intervals at every checkpoint contain f_L
    bad = 0
    for t in range(200):
        for width in (0.5, 0.05, 0.005):
            lo, hi, _, _ = replicate(np.random.default_rng(t), "healthy", width)
            f = replicate(np.random.default_rng(t), "healthy")[2]
            bad += not (lo - 1e-12 <= f <= hi + 1e-12)
    print(f"containment violations in 600 interval/full-run pairs: {bad}\n")
    sd = np.std([r[2] for r in full["healthy"]])
    print(
        f"{'design':32} {'variant':8} {'replicates':>10} {'steps/rep':>9} {'cost':>8} {'pass':>5}"
    )
    for v in ("healthy", "broken"):
        for decl, extra in (("bounds", {}), ("var=(2sd)^2", {"variance": (2 * sd) ** 2})):
            plan = plan_for(CLAIM, **extra)
            out = [
                run_test(lambda rng: replicate(rng, v)[2], plan, seed=t)
                for t in range(args.trials)
            ]
            n = np.mean([o.n for o in out])
            print(
                f"{'baseline full runs, ' + decl:32} {v:8} {n:10.1f} {HORIZON + 10:9.0f} "
                f"{n * (HORIZON + 10):8.0f} {np.mean([o.passed for o in out]):5.2f}"
            )
        for width, decl in (
            (0.02, {}),
            (0.005, {}),
            (0.001, {}),
            (0.005, {"variance": (2 * sd) ** 2}),
        ):
            cfg = make_config(CLAIM, **decl)
            ns, costs, passes = [], [], 0
            for t in range(args.trials):
                r = np.random.default_rng(1000 + t)
                test, cost = IntervalTest(cfg), 0.0
                while True:
                    lo, hi, _, c = replicate(r, v, width)
                    cost += c
                    out = test.update(lo, hi)
                    if out:
                        break
                ns.append(test.n)
                costs.append(cost)
                passes += out == "pass"
            lab = f"certified, width {width}" + (", var" if decl else "")
            print(
                f"{lab:32} {v:8} {np.mean(ns):10.1f} "
                f"{np.mean(costs) / np.mean(ns):9.1f} {np.mean(costs):8.0f} {passes / args.trials:5.2f}"
            )


def error_check(trials=300):
    """At budgets 0.1: claims whose BAD boundary (pass side) or OK boundary
    (fail side) sits on the healthy E f_L = 0.0325 (estimated on 4000 runs)."""
    mu = np.mean([replicate(np.random.default_rng(10**6 + i))[2] for i in range(4000)])
    for label, expected, want in (
        ("BAD boundary", mu - 0.02, "pass"),
        ("OK boundary", mu, "fail"),
    ):
        cfg = make_config(
            dict(CLAIM, expected=expected, atol=0.01, failure_prob=0.1, miss_prob=0.1)
        )
        bad = 0
        for t in range(trials):
            r = np.random.default_rng(2000 + t)
            test = IntervalTest(cfg)
            while (out := test.update(*replicate(r, "healthy", 0.005)[:2])) is None:
                pass
            bad += out == want
        print(
            f"E f_L on the {label}: P({want}) = {bad / trials:.3f} (budget 0.1, {trials} trials)"
        )


if __name__ == "__main__":
    main()
    error_check()
