"""Measured cost of each within-run scheme on the shared problems.

For every scheme and variant, runs the outer sequential test (``core``) on
real runs of the procedure with seeds 1000..1000+trials-1 and reports runs
used, procedure steps (including evaluation cost) and wall time.

    uv run python research/efficiency/within_run/savings.py --group linreg [--trials 20]
    uv run python research/efficiency/within_run/savings.py --group moons
    uv run python research/efficiency/within_run/savings.py --group online
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from certify import CertifiedReaches, PrequentialBlockReaches
from core import (
    BestClipped,
    Final,
    HittingTime,
    IntervalSequentialTest,
    Reaches,
    ReachesAndStays,
    RunStatistic,
    plan_for,
    run_outer,
)
from streams import LINREG, ONLINE, linreg_stream, moons_stream, online_moons_stream

BASE = dict(failure_prob=1e-8, miss_prob=1e-2, bounds=(0.0, 1.0))


def claim(**kw):
    c = dict(BASE)
    c.update(kw)
    return c


class RunToEnd(RunStatistic):
    """Wraps a statistic but never stops the run before ``horizon`` (ablation)."""

    def __init__(self, inner, horizon):
        self.inner, self.T = inner, horizon
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        if not self.inner.done:
            self.inner.observe(obs)
        if obs.step >= self.T:
            self.lo, self.up, self.done = self.inner.lo, self.inner.up, True


class WindowMean(RunStatistic):
    """Prequential: mean minibatch accuracy over the last ``k`` steps (free)."""

    def __init__(self, k, horizon):
        self.k, self.T, self.acc = k, horizon, []
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        if obs.step > self.T - self.k:
            self.acc.append(obs.payload["preq"].mean())
        if obs.step >= self.T:
            self.lo = self.up = float(np.mean(self.acc))
            self.done = True


class HoldoutFinal(RunStatistic):
    """Accuracy of the final iterate on ``n`` fresh held-out points."""

    def __init__(self, n, horizon):
        self.n, self.T = n, horizon
        self.lo, self.up = 0.0, 1.0

    def observe(self, obs):
        if obs.step >= self.T:
            ev = obs.payload["eval"]
            self.lo = self.up = float(ev.correct(self.n).mean())
            self.extra_cost += self.n * ev.point_cost
            self.done = True


def run_scheme(name, make_run, make_stat, clm, slack, trials, variants=("healthy", "broken")):
    props = {"bounds": clm["bounds"]}
    if "variance" in clm:
        props["variance"] = clm["variance"]
    plan = plan_for(clm)
    for v in variants:
        runs, steps, secs, passes, capped, ev = [], [], [], 0, 0, []
        for t in range(trials):
            test = IntervalSequentialTest(plan.config, props, plan.alpha_seq, plan.beta_seq, slack)
            rng = np.random.default_rng(1000 + t)
            t0 = time.perf_counter()
            res = run_outer(partial(make_run, variant=v), make_stat, test, rng, plan.n_max)
            secs.append(time.perf_counter() - t0)
            runs.append(res.runs)
            steps.append(res.steps)
            ev.append(res.eval_steps)
            passes += res.decision == "pass"
            capped += res.capped
        print(
            f"{name:44s} {v:8s} pass {100 * passes / trials:4.0f}%  runs {np.mean(runs):6.1f} "
            f"(max {np.max(runs):4d})  steps {np.mean(steps):8.0f}  steps/run "
            f"{np.sum(steps) / np.sum(runs):6.0f} (eval {np.sum(ev) / np.sum(runs):4.0f})  wall {np.mean(secs):6.2f}s"
            + (f"  CAPPED {capped}" if capped else ""),
            flush=True,
        )


def sd_of(stat_factory, make_run, n=40, variant="healthy"):
    vals = []
    for s in range(n):
        st = stat_factory()
        r = make_run(np.random.default_rng(s), variant=variant)
        for o in r:
            st.observe(o)
            if st.done:
                break
        vals.append(st.lo)
    return float(np.std(vals))


def linreg(trials):
    base = claim(**LINREG.claim) | {"bounds": (0.0, 1.0)}
    mk = linreg_stream
    sd_final = sd_of(lambda: Final(800), mk)
    sd_best = sd_of(lambda: BestClipped(-1.0, 800), mk)
    print(f"# linreg: sd(final) = {sd_final:.5f}, sd(best iterate) = {sd_best:.5f}")
    run_scheme(
        "final metric, bounds (baseline)", mk, lambda: Final(800), base, 0.0, max(trials // 2, 5)
    )
    run_scheme(
        "final metric, var=(2sd)^2 (baseline)",
        mk,
        lambda: Final(800),
        base | {"variance": (2 * sd_final) ** 2},
        0.0,
        trials,
    )
    for c in (0.01, 0.005):
        run_scheme(
            f"best iterate <= .02, stop at {c}, bounds",
            mk,
            lambda c=c: BestClipped(c, 800),
            base,
            0.0,
            max(trials // 2, 5),
        )
        run_scheme(
            f"best iterate <= .02, stop at {c}, var",
            mk,
            lambda c=c: BestClipped(c, 800),
            base | {"variance": (2 * sd_best) ** 2},
            0.0,
            trials,
        )
    for T in (400, 200):
        r80 = claim(expected=0.8, atol=0.1, side="greater")
        run_scheme(
            f"P(reach .01 by {T}) >= .8 [BAD<=.6], run to T",
            mk,
            lambda T=T: RunToEnd(Reaches(0.01, T), T),
            r80,
            0.0,
            trials,
        )
        run_scheme(
            f"P(reach .01 by {T}) >= .8 [BAD<=.6], stop at hit",
            mk,
            lambda T=T: Reaches(0.01, T),
            r80,
            0.0,
            trials,
        )
        run_scheme(
            f"P(reach .01 by {T}) >= .95 [BAD<=.9], stop at hit",
            mk,
            lambda T=T: Reaches(0.01, T),
            claim(expected=0.95, atol=0.025, side="greater"),
            0.0,
            trials,
        )
    run_scheme(
        "P(reach .01 by 400) >= .98 [BAD<=.96], stop at hit",
        mk,
        lambda: Reaches(0.01, 400),
        claim(expected=0.98, atol=0.01, side="greater"),
        0.0,
        trials,
    )
    run_scheme(
        "P(reach .01, stay <=.02 for 100, by 400) >= .8",
        mk,
        lambda: ReachesAndStays(0.01, 0.02, 100, 400),
        claim(expected=0.8, atol=0.1, side="greater"),
        0.0,
        trials,
    )
    run_scheme(
        "E[tau_.01 ^ 400]/400 <= .5 [BAD>=.75], stop at hit",
        mk,
        lambda: HittingTime(0.01, 400),
        claim(expected=0.5, atol=0.125, side="less"),
        0.0,
        trials,
    )


def moons(trials):
    delta = 0.01
    r80 = claim(expected=0.8, atol=0.1, side="greater")
    for theta, every in ((0.9, 20), (0.9, 50), (0.88, 20)):
        K = 300 // every
        run_scheme(
            f"P(acc >= {theta} certified, every {every}) >= .8",
            partial(moons_stream, every=every),
            lambda theta=theta, K=K: CertifiedReaches(theta, K, delta),
            r80,
            delta,
            trials,
        )


def online(trials):
    T = ONLINE["horizon"]
    delta = 0.01
    mean_claim = claim(expected=0.93, atol=0.02, side="greater")
    mk_eval = partial(online_moons_stream, every=T)
    sd_h = sd_of(lambda: HoldoutFinal(2000, T), mk_eval)
    sd_p = sd_of(lambda: WindowMean(100, T), mk_eval)
    print(
        f"# online: sd(holdout final, 2000 pts) = {sd_h:.4f}, sd(prequential window 100) = {sd_p:.4f}"
    )
    for n in (2000, 200):
        run_scheme(
            f"E[acc_T] >= .93, holdout {n}, bounds",
            mk_eval,
            lambda n=n: HoldoutFinal(n, T),
            mean_claim,
            0.0,
            trials,
        )
    run_scheme(
        "E[acc_T] >= .93, holdout 2000, var",
        mk_eval,
        lambda: HoldoutFinal(2000, T),
        mean_claim | {"variance": (2 * sd_h) ** 2},
        0.0,
        trials,
    )
    run_scheme(
        "E[window acc] >= .93, prequential, bounds",
        mk_eval,
        lambda: WindowMean(100, T),
        mean_claim,
        0.0,
        trials,
    )
    run_scheme(
        "E[window acc] >= .93, prequential, var",
        mk_eval,
        lambda: WindowMean(100, T),
        mean_claim | {"variance": (2 * sd_p) ** 2},
        0.0,
        trials,
    )
    r80 = claim(expected=0.8, atol=0.1, side="greater")
    for theta in (0.93, 0.95):
        run_scheme(
            f"P(block-50 acc >= {theta}, prequential) >= .8",
            online_moons_stream,
            lambda theta=theta: PrequentialBlockReaches(theta, 50, T, delta),
            r80,
            delta,
            trials,
        )
        run_scheme(
            f"P(acc >= {theta}, holdout every 50) >= .8",
            partial(online_moons_stream, every=50),
            lambda theta=theta: CertifiedReaches(theta, T // 50, delta),
            r80,
            delta,
            trials,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("linreg", "moons", "online"), required=True)
    ap.add_argument("--trials", type=int, default=20)
    a = ap.parse_args()
    {"linreg": linreg, "moons": moons, "online": online}[a.group](a.trials)
