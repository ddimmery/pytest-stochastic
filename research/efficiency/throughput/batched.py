"""Vectorised replicates of the shared problems, with per-replicate seed streams.

The design rule everything in this thread rests on:

    replicate i is a deterministic function of its own seed stream
    ``SeedSequence(seed, spawn_key=(i,))`` and of nothing else.

Then it does not matter whether replicate i is computed alone, inside a
batch of K, in a worker process, or read from a cache: the value is the same,
so the sequential test sees the same stream and reaches the same verdict at
the same n.  (``SeedSequence(seed).spawn(N)[i]`` is the same stream; the
``spawn_key`` form gives random access to index i.)

Each ``*_batch(rngs, variant)`` below trains ``len(rngs)`` replicates at once
as one array program (the vmap pattern), consuming each replicate's
generator in exactly the order ``problems.<Problem>.run`` consumes it, so
the batched replicate k equals ``Problem.run(rngs[k])`` up to floating-point
rounding of the batched linear algebra (checked by ``check_equivalence``).

    OPENBLAS_NUM_THREADS=1 uv run python research/efficiency/throughput/batched.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # timings on one core

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from problems import PROBLEMS, LinRegSGD, MetropolisMean, MoonsMLP, make_moons


def replicate_rng(seed: int, i: int) -> np.random.Generator:
    """The generator of replicate *i* of a test run with root *seed*."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i,)))


def replicate_rngs(seed: int, start: int, count: int) -> list[np.random.Generator]:
    return [replicate_rng(seed, i) for i in range(start, start + count)]


@dataclass
class BatchTrace:
    """``Trace`` with a leading replicate axis on every array."""

    checkpoints: np.ndarray
    metric: np.ndarray  # (K, n_checkpoints)
    curve: np.ndarray  # (K, horizon)
    aux: dict[str, np.ndarray]
    extras: dict[str, object] = field(default_factory=dict)

    @property
    def final(self) -> np.ndarray:
        return self.metric[:, -1]


# ---------------------------------------------------------------------------
# Moons MLP
# ---------------------------------------------------------------------------


def moons_batch(rngs, variant="healthy", horizon=None, prob: MoonsMLP | None = None) -> BatchTrace:
    p = prob or PROBLEMS["moons_mlp"]
    horizon = p.horizon if horizon is None else horizon
    lr = 0.5 if variant == "healthy" else 0.005
    n, h, K = p.n_train, p.hidden, len(rngs)
    X = np.empty((K, n, 2))
    L = np.empty((K, n))
    W1 = np.empty((K, 2, h))
    W2 = np.empty((K, h))
    XT = np.empty((K, p.n_test, 2))
    LT = np.empty((K, p.n_test))
    # Per-replicate draws, in the order MoonsMLP.run makes them.
    for k, r in enumerate(rngs):
        X[k], L[k] = make_moons(n, r)
        W1[k] = r.standard_normal((2, h))
        W2[k] = r.standard_normal(h) / np.sqrt(h)
        XT[k], LT[k] = make_moons(p.n_test, r)
    B1 = np.zeros((K, h))
    B2 = np.zeros(K)
    aux = {
        "label_frac": L.mean(axis=1),
        "w1_sq": (W1**2).mean(axis=(1, 2)),
        "w2_sq": (W2**2).mean(axis=1),
        "test_label_frac": LT.mean(axis=1),
    }
    ck = [c for c in p.checkpoints if c <= horizon]
    metric = np.empty((K, len(ck)))
    curve = np.empty((K, horizon))
    XtT = X.transpose(0, 2, 1)
    j = 0
    for step in range(1, horizon + 1):
        hdn = np.tanh(X @ W1 + B1[:, None, :])  # (K, n, h)
        z = (hdn @ W2[:, :, None])[:, :, 0] + B2[:, None]
        pr = 1.0 / (1.0 + np.exp(-z))
        curve[:, step - 1] = -np.mean(
            L * np.log(pr + 1e-12) + (1 - L) * np.log(1 - pr + 1e-12), axis=1
        )
        g = (pr - L) / n  # (K, n)
        gh = g[:, :, None] * W2[:, None, :] * (1.0 - hdn**2)
        W2 = W2 - lr * (hdn.transpose(0, 2, 1) @ g[:, :, None])[:, :, 0]
        B2 = B2 - lr * g.sum(axis=1)
        W1 = W1 - lr * (XtT @ gh)
        B1 = B1 - lr * gh.sum(axis=1)
        if step in ck:
            zt = (np.tanh(XT @ W1 + B1[:, None, :]) @ W2[:, :, None])[:, :, 0] + B2[:, None]
            pt = 1.0 / (1.0 + np.exp(-zt))
            metric[:, j] = np.mean((pt > 0.5) == LT, axis=1)
            j += 1
    extras = {
        "weights": (W1, B1, W2, B2),
        "brier": np.mean((pt - LT) ** 2, axis=1),  # test Brier score at the horizon
        "weight_norm": np.sqrt((W1**2).sum(axis=(1, 2)) + (W2**2).sum(axis=1)),
    }
    return BatchTrace(np.array(ck), metric, curve, aux, extras)


# ---------------------------------------------------------------------------
# Linear-regression SGD
# ---------------------------------------------------------------------------


def linreg_batch(
    rngs, variant="healthy", horizon=None, prob: LinRegSGD | None = None
) -> BatchTrace:
    p = prob or PROBLEMS["linreg_sgd"]
    horizon = p.horizon if horizon is None else horizon
    d, B, K = p.d, p.batch, len(rngs)
    # LinRegSGD.run draws x (B, d) then eps (B,) at every step; a Generator's
    # standard_normal stream is sequential, so one draw of the whole run's
    # normals per replicate, split the same way, reproduces it exactly.
    per = B * d + B
    Z = np.stack([r.standard_normal(horizon * per) for r in rngs]).reshape(K, horizon, per)
    Xs = Z[:, :, : B * d].reshape(K, horizon, B, d)
    Es = p.noise * Z[:, :, B * d :]
    ws = p.w_star
    norm = float(ws @ ws)
    w = np.zeros((K, d))
    ck = [c for c in p.checkpoints if c <= horizon]
    metric = np.empty((K, len(ck)))
    curve = np.empty((K, horizon))
    j = 0
    for step in range(1, horizon + 1):
        x = Xs[:, step - 1]  # (K, B, d)
        y = x @ ws + Es[:, step - 1]
        r = y - (x @ w[:, :, None])[:, :, 0]
        curve[:, step - 1] = np.mean(r**2, axis=1)
        grad = (x.transpose(0, 2, 1) @ r[:, :, None])[:, :, 0] / B
        if variant == "broken":
            grad = grad - 0.3 * w
        w = w + p.lr * grad
        if step in ck:
            diff = w - ws
            metric[:, j] = np.minimum(1.0, (diff**2).sum(axis=1) / norm)
            j += 1
    aux = {
        "noise_sq_mean": (Es[:, :horizon] ** 2).mean(axis=(1, 2)),
        "x_sq_mean": (Xs[:, :horizon] ** 2).mean(axis=(1, 2, 3)),
    }
    return BatchTrace(np.array(ck), metric, curve, aux, {"w": w})


# ---------------------------------------------------------------------------
# Random-walk Metropolis (vectorised over chains)
# ---------------------------------------------------------------------------


def metropolis_batch(
    rngs, variant="healthy", horizon=None, prob: MetropolisMean | None = None
) -> BatchTrace:
    p = prob or PROBLEMS["metropolis_mean"]
    horizon = p.horizon if horizon is None else horizon
    drift = 0.0 if variant == "healthy" else 0.25
    K = len(rngs)
    props = np.empty((K, horizon))
    us = np.empty((K, horizon))
    for k, r in enumerate(rngs):
        props[k] = p.step_size * r.standard_normal(horizon) + drift
        us[k] = np.log(r.uniform(size=horizon))
    x = np.full(K, -3.0)
    lp = p.logp(x)
    xs = np.empty((K, horizon))
    accepted = np.zeros(K)
    for t in range(horizon):
        xn = x + props[:, t]
        lpn = p.logp(xn)
        acc = us[:, t] < lpn - lp
        x = np.where(acc, xn, x)
        lp = np.where(acc, lpn, lp)
        accepted += acc
        xs[:, t] = x
    ck = [c for c in p.checkpoints if c <= horizon]
    metric = np.stack([np.clip(xs[:, c // 10 : c].mean(axis=1), -4.0, 5.0) for c in ck], axis=1)
    aux = {"prop_mean": props.mean(axis=1)}
    return BatchTrace(np.array(ck), metric, xs, aux, {"accept_rate": accepted / horizon})


BATCHED = {
    "moons_mlp": moons_batch,
    "linreg_sgd": linreg_batch,
    "metropolis_mean": metropolis_batch,
}


def batch_sampler(name: str, variant: str = "healthy"):
    """``f(rngs) -> array of K final statistics`` for a shared problem."""
    fn = BATCHED[name]
    return lambda rngs: fn(rngs, variant).final


def serial_sampler(name: str, variant: str = "healthy"):
    """``f(rng) -> one final statistic`` (the unbatched reference)."""
    prob = PROBLEMS[name]
    return lambda rng: prob.sample(rng, variant)


# ---------------------------------------------------------------------------
# Checks and timings
# ---------------------------------------------------------------------------


def check_equivalence(name: str, variant: str, count: int = 64, seed: int = 11) -> dict:
    """Batched replicate k vs ``Problem.run(replicate_rng(seed, k))``."""
    prob = PROBLEMS[name]
    ref = np.array([prob.run(replicate_rng(seed, i), variant).metric for i in range(count)])
    bat = BATCHED[name](replicate_rngs(seed, 0, count), variant).metric
    diff = np.abs(ref - bat)
    return {
        "max_abs_diff": float(diff.max()),
        "frac_differing": float(np.mean(diff > 0)),
        "max_diff_in_test_points": float(diff.max() * getattr(prob, "n_test", 1)),
    }


def time_batched(name: str, ks, variant="healthy", budget=1.5, seed=0) -> dict[int, float]:
    """Wall seconds per replicate, batched with K replicates per call."""
    out = {}
    fn = BATCHED[name]
    for K in ks:
        reps, t, i = 0, 0.0, 0
        while t < budget or reps < 2 * K:
            rngs = replicate_rngs(seed, i, K)
            t0 = time.perf_counter()
            fn(rngs, variant)
            t += time.perf_counter() - t0
            reps += K
            i += K
        out[K] = t / reps
    return out


def time_serial(name: str, variant="healthy", budget=1.5, seed=0) -> float:
    prob = PROBLEMS[name]
    reps, t = 0, 0.0
    while t < budget or reps < 3:
        r = replicate_rng(seed, reps)
        t0 = time.perf_counter()
        prob.run(r, variant)
        t += time.perf_counter() - t0
        reps += 1
    return t / reps


def main():
    print("Equivalence of batched and unbatched replicates (same per-replicate seed):")
    for name in BATCHED:
        for v in ("healthy", "broken"):
            print(f"  {name:16} {v:8} {check_equivalence(name, v)}")
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    print("\nWall time per replicate (ms), one core (OPENBLAS_NUM_THREADS=1):")
    print(f"{'problem':16} {'serial':>8} " + " ".join(f"{'K=' + str(k):>8}" for k in ks))
    for name in BATCHED:
        ser = time_serial(name)
        bt = time_batched(name, ks)
        print(f"{name:16} {1e3 * ser:8.2f} " + " ".join(f"{1e3 * bt[k]:8.3f}" for k in ks))
        print(f"{'  speed-up':16} {'1':>8} " + " ".join(f"{ser / bt[k]:8.1f}" for k in ks))
        print(
            f"{'  batch call (ms)':16} {'':8} " + " ".join(f"{1e3 * bt[k] * k:8.1f}" for k in ks)
        )


if __name__ == "__main__":
    main()
