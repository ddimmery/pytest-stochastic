"""End-to-end error rates of the two-level tests at measurable budgets.

failure_prob = miss_prob = 0.1.  Each scenario puts the run-level truth
exactly on a hypothesis boundary (BAD boundary: P(Y = 1) = m_bad; OK
boundary: P(Y = 1) = expected) and measures how often the outer test makes
the error it is supposed to make at most 10% of the time.

Runs are drawn from pools precomputed with the real within-run machinery, so
the pool's empirical law *is* the truth of the simulation:

C1  linreg_sgd, Y = 1{rel. error <= 0.01 by step 400}, exact (known w*);
    a mixture of healthy runs (always hit) and broken runs (never hit).
C2  CertifiedReaches, synthetic runs with known true accuracies, delta =
    0.1: the runs that do not hit sit just below theta at every checkpoint
    (most likely to be falsely certified), the runs that hit do so at a
    single checkpoint exactly at theta (most likely to be falsely certified
    as a miss).
C3  PrequentialBlockReaches, synthetic per-step accuracies that oscillate
    within each block (time-varying means), same adversarial layout.

For C2/C3 the outer test is watched for 500 runs (beyond n_max), with
tests/2 outer tests per row.  Columns: P(pass), P(fail) decided by the
sequential stage, fraction still undecided at the cap (decided there by the fixed-n rule in the package;
the prototype does not implement it), mean runs.

    uv run python research/efficiency/within_run/calibration.py [--tests 2000]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from certify import CertifiedReaches, PrequentialBlockReaches
from core import IntervalSequentialTest, Obs, Reaches, plan_for
from streams import linreg_stream

CLAIM = dict(
    expected=0.8, atol=0.1, side="greater", bounds=(0.0, 1.0), failure_prob=0.1, miss_prob=0.1
)
M_BAD, MU0 = 0.6, 0.8


def outer(pool_one, pool_zero, w_one, slack, tests, seed, cap=None):
    """pool_*: arrays of (lo, up) for runs with Y = 1 / Y = 0; P(Y = 1) = w_one.

    ``cap`` overrides n_max, to watch the sequential stage for longer than the
    package would (Ville's inequality covers every n).
    """
    plan = plan_for(CLAIM)
    n_cap = cap or plan.n_max
    rng = np.random.default_rng(seed)
    passes = fails = capped = 0
    runs = []
    for _ in range(tests):
        t = IntervalSequentialTest(
            plan.config, {"bounds": (0.0, 1.0)}, plan.alpha_seq, plan.beta_seq, slack
        )
        d = None
        for i in range(n_cap):
            pool = pool_one if rng.random() < w_one else pool_zero
            lo, up = pool[rng.integers(len(pool))]
            d = t.update(lo, up)
            if d is not None:
                break
        runs.append(i + 1)
        passes += d == "pass"
        fails += d == "fail"
        capped += d is None
    return passes / tests, fails / tests, capped / tests, float(np.mean(runs))


def c1_pool(n=3000):
    one, zero = [], []
    for s in range(n):
        for variant, out in (("healthy", one), ("broken", zero)):
            st = Reaches(0.01, 400)
            for o in linreg_stream(np.random.default_rng(10_000 + s), variant, horizon=400):
                st.observe(o)
                if st.done:
                    break
            out.append((st.lo, st.up))
    one, zero = np.array(one), np.array(zero)
    print(
        f"C1 pool: P(hit | healthy) = {one[:, 0].mean():.4f}, P(hit | broken) = {zero[:, 0].mean():.4f}"
    )
    return one, zero


class SynthEval:
    """A checkpoint whose true accuracy is ``acc``; points are Bernoulli(acc)."""

    point_cost = 0.0

    def __init__(self, acc, rng):
        self.acc, self.rng = acc, rng

    def correct(self, n):
        return (self.rng.random(n) < self.acc).astype(np.float64)


def c2_pool(n, delta, theta=0.9, K=6, seed=1):
    rng = np.random.default_rng(seed)

    def one_run(accs):
        st = CertifiedReaches(theta, K, delta)
        for k, a in enumerate(accs):
            st.observe(Obs(k + 1, 0.0, None, SynthEval(a, rng)))
            if st.done:
                break
        return st.lo, st.up

    below = theta - 1e-9
    hard_zero = [one_run([below] * K) for _ in range(n)]  # Y = 0, most likely false hit
    easy_one = [one_run([0.8, 0.97] + [0.97] * (K - 2)) for _ in range(n)]  # Y = 1
    hard_one = [one_run([0.7] * (K - 1) + [theta]) for _ in range(n)]  # Y = 1 at exactly theta
    easy_zero = [one_run([0.7] * K) for _ in range(n)]  # Y = 0
    hz, eo, ho, ez = map(np.array, (hard_zero, easy_one, hard_one, easy_zero))
    print(
        f"C2 pool (delta={delta}): P(lo > Y | hard Y=0) = {hz[:, 0].mean():.4f}, "
        f"P(up < Y | hard Y=1) = {(ho[:, 1] < 1).mean():.4f}; "
        f"easy runs: P(lo=1 | Y=1) = {eo[:, 0].mean():.3f}, P(up=0 | Y=0) = {(ez[:, 1] == 0).mean():.3f}"
    )
    return hz, eo, ho, ez


def c3_pool(n, delta, theta=0.9, block=50, T=600, B=32, seed=2):
    rng = np.random.default_rng(seed)

    def one_run(block_means, wiggle):
        st = PrequentialBlockReaches(theta, block, T, delta)
        step = 0
        for m in block_means:
            for j in range(block):
                step += 1
                mu = float(np.clip(m + (wiggle if j % 2 else -wiggle), 0, 1))
                st.observe(Obs(step, 1.0, None, {"preq": (rng.random(B) < mu).astype(np.float64)}))
                if st.done:
                    return st.lo, st.up
        return st.lo, st.up

    nb = T // block
    hz = np.array([one_run([theta - 1e-9] * nb, 0.05) for _ in range(n)])
    eo = np.array([one_run([0.8] + [0.97] * (nb - 1), 0.02) for _ in range(n)])
    ho = np.array([one_run([0.7] * (nb - 1) + [theta], 0.05) for _ in range(n)])
    ez = np.array([one_run([0.7] * nb, 0.05) for _ in range(n)])
    print(
        f"C3 pool (delta={delta}): P(lo > Y | hard Y=0) = {hz[:, 0].mean():.4f}, "
        f"P(up < Y | hard Y=1) = {(ho[:, 1] < 1).mean():.4f}; "
        f"easy runs: P(lo=1 | Y=1) = {eo[:, 0].mean():.3f}, P(up=0 | Y=0) = {(ez[:, 1] == 0).mean():.3f}"
    )
    return hz, eo, ho, ez


def report(label, res):
    p, f, c, r = res
    print(f"  {label:58s} P(pass) {p:.3f}  P(fail) {f:.3f}  capped {c:.3f}  runs {r:6.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=3000)
    a = ap.parse_args()
    T = a.tests
    print("budgets: failure_prob = miss_prob = 0.1; claim P(Y=1) >= 0.8, BAD <= 0.6")

    one, zero = c1_pool(a.pool)
    report(
        "C1 BAD boundary (P(hit) = 0.6): miss rate = P(pass)", outer(one, zero, M_BAD, 0.0, T, 11)
    )
    report(
        "C1 OK boundary (P(hit) = 0.8): false-fail rate = P(fail)",
        outer(one, zero, MU0, 0.0, T, 12),
    )

    for name, pool_fn in (("C2", c2_pool), ("C3", c3_pool)):
        delta = 0.1
        hz, eo, ho, ez = pool_fn(a.pool, delta)
        tc, cap = a.tests // 2, 500
        report(
            f"{name} BAD boundary, slack = delta: P(pass)",
            outer(eo, hz, M_BAD, delta, tc, 21, cap),
        )
        report(
            f"{name} BAD boundary, no slack (invalid): P(pass)",
            outer(eo, hz, M_BAD, 0.0, tc, 22, cap),
        )
        report(
            f"{name} OK boundary, slack = delta: P(fail)", outer(ho, ez, MU0, delta, tc, 23, cap)
        )


if __name__ == "__main__":
    main()
