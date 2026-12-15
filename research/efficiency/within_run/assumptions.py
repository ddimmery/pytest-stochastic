"""What a run-time stopping rule for the *final-iterate* claim would have to trust.

A run can be stopped before its horizon without changing the claim only if
the final metric is (approximately) determined by what has been seen.  This
measures how far that is from true on the shared problems:

* linreg_sgd: after first reaching relative error 0.01 at tau, how large does
  the error get later, and how often is the final error above 0.01 / 0.02?
  How biased is the error at step t as a stand-in for step 800 (the
  "stationary from step ~200" assumption)?
* moons_mlp: is held-out accuracy monotone after it first reaches 0.9?  Is
  the full-batch training loss monotone (descent lemma; checkable)?

    uv run python research/efficiency/within_run/assumptions.py
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from problems import LinRegSGD, MoonsMLP

N = 400


def linreg():
    p = LinRegSGD()
    p.checkpoints = tuple(range(1, 801))
    M = np.array([p.run(np.random.default_rng(50_000 + s)).metric for s in range(N)])
    tau = np.argmax(M <= 0.01, axis=1)  # index (step - 1)
    after = np.array([M[i, t:].max() for i, t in enumerate(tau)])
    print(
        f"linreg healthy, {N} runs: first hit of 0.01 at step median {np.median(tau) + 1:.0f}, max {tau.max() + 1}"
    )
    print(
        f"  max error after the hit: median {np.median(after):.4f}, 99th pct {np.quantile(after, 0.99):.4f}, max {after.max():.4f}"
    )
    print(
        f"  P(final > 0.01) = {(M[:, -1] > 0.01).mean():.4f}, P(final > 0.02) = {(M[:, -1] > 0.02).mean():.4f}"
    )
    tail = M[:, 400:].mean(axis=1)
    print(
        f"  between-run s.d.: final error {M[:, -1].std():.5f}, mean error over steps 401-800 {tail.std():.5f}"
    )
    mean = M.mean(axis=0)
    for t in (150, 200, 300, 400):
        sd = M[:, t - 1].std() / np.sqrt(N)
        print(f"  E[err_{t}] - E[err_800] = {mean[t - 1] - mean[-1]:+.5f} (s.e. {sd:.5f})")


def moons():
    p = MoonsMLP()
    p.checkpoints = tuple(range(10, 301, 10))
    for v in ("healthy", "broken"):
        runs = [p.run(np.random.default_rng(60_000 + s), v) for s in range(N // 2)]
        A = np.array([r.metric for r in runs])
        mono_loss = np.mean([np.all(np.diff(r.curve) <= 1e-12) for r in runs])
        drops = A[:, :-1] - np.minimum.accumulate(A[:, ::-1], axis=1)[:, ::-1][:, 1:]
        worst_drop = (np.maximum.accumulate(A, axis=1) - A).max(axis=1)
        print(
            f"moons {v}, {N // 2} runs: training loss monotone in {100 * mono_loss:.0f}% of runs; "
            f"largest later drop in held-out acc: median {np.median(worst_drop):.4f}, "
            f"max {worst_drop.max():.4f}"
        )
        del drops
        print(
            f"  mean held-out acc at steps 150/250/300: {A[:, 14].mean():.3f}/{A[:, 24].mean():.3f}/{A[:, 29].mean():.3f}; "
            f"P(max acc >= .88) = {(A.max(axis=1) >= 0.88).mean():.3f}"
        )
        if v == "healthy":
            hit = A >= 0.9
            ok = hit.any(axis=1)
            idx = hit.argmax(axis=1)
            fin = A[ok, -1]
            print(
                f"  reached 0.9 in {100 * ok.mean():.0f}%; of those, P(final < 0.9) = {(fin < 0.9).mean():.3f}, "
                f"final - acc at hit: min {np.min(fin - A[ok, idx[ok]]):+.4f}"
            )


def certification(n=100):
    """How often a moons run certifies a hit (lo = 1) / cannot certify a miss (up = 1)."""
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from certify import CertifiedReaches
    from streams import moons_stream

    for theta, every in ((0.9, 50), (0.88, 20)):
        for v in ("healthy", "broken"):
            lo, up = [], []
            for s in range(n):
                st = CertifiedReaches(theta, 300 // every, 0.01)
                for o in moons_stream(np.random.default_rng(70_000 + s), v, every=every):
                    st.observe(o)
                    if st.done:
                        break
                lo.append(st.lo)
                up.append(st.up)
            print(
                f"moons certified theta={theta} every {every}, {v}: P(lo=1) = {np.mean(lo):.2f}, "
                f"P(up=1) = {np.mean(up):.2f}"
            )


def online(n=40):
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from streams import ONLINE, online_moons_stream

    for v in ("healthy", "broken"):
        acc = []
        for s in range(n):
            for o in online_moons_stream(
                np.random.default_rng(80_000 + s), v, every=ONLINE["horizon"]
            ):
                pass
            acc.append(o.payload["eval"].correct(20_000).mean())
        print(f"online moons {v}: final accuracy mean {np.mean(acc):.3f} (s.d. {np.std(acc):.4f})")


if __name__ == "__main__":
    linreg()
    moons()
    certification()
    online()
