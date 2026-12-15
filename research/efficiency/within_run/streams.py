"""Generator-style versions of the shared problems (one run = one generator).

A run yields an ``Obs`` after every step (or every checkpoint); the consumer
may ``close()`` it at any time, which is how a run is stopped early.  The
procedures and their use of ``rng`` are those of ``problems.py``:
``linreg_stream`` reproduces ``LinRegSGD.run`` exactly (checked in
``check_streams``); ``moons_stream`` trains the same network on the same
data but evaluates on a lazily drawn, unlimited stream of fresh test points
instead of a fixed set of 2000.

``online_moons_stream`` is a streaming variant (fresh minibatch every step)
used for the prequential experiments: each minibatch is scored by the
current weights *before* the update, which is a free, unbiased evaluation of
the current iterate.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from core import Obs  # noqa: E402
from problems import LinRegSGD, MoonsMLP, make_moons  # noqa: E402

LINREG = LinRegSGD()
MOONS = MoonsMLP()


def linreg_stream(rng: np.random.Generator, variant: str = "healthy", horizon: int = 800) -> Iterator[Obs]:
    """Yields Obs(step, 1, rel. squared distance to w*, prequential minibatch loss)."""
    p = LINREG
    d, B = p.d, p.batch
    w = np.zeros(d)
    ws = p.w_star
    norm = float(ws @ ws)
    for step in range(1, horizon + 1):
        x = rng.standard_normal((B, d))
        eps = p.noise * rng.standard_normal(B)
        y = x @ ws + eps
        r = y - x @ w
        loss = float(np.mean(r**2))
        grad = x.T @ r / B
        if variant == "broken":
            grad = grad - 0.3 * w
        w = w + p.lr * grad
        diff = w - ws
        yield Obs(step, 1.0, min(1.0, float(diff @ diff) / norm), loss)


class Evaluator:
    """Draws fresh labelled points and scores a fixed model: iid 0/1 outcomes."""

    def __init__(self, model, eval_rng, point_cost):
        self.model, self.rng, self.point_cost = model, eval_rng, point_cost

    def correct(self, n: int) -> np.ndarray:
        w1, b1, w2, b2 = self.model
        x, lab = make_moons(n, self.rng)
        p = 1.0 / (1.0 + np.exp(-(np.tanh(x @ w1 + b1) @ w2 + b2)))
        return ((p > 0.5) == lab).astype(np.float64)

    def true_accuracy(self, n: int = 200_000, seed: int = 0) -> float:
        w1, b1, w2, b2 = self.model
        x, lab = make_moons(n, np.random.default_rng(seed))
        p = 1.0 / (1.0 + np.exp(-(np.tanh(x @ w1 + b1) @ w2 + b2)))
        return float(np.mean((p > 0.5) == lab))


def moons_stream(
    rng: np.random.Generator, variant: str = "healthy", every: int = 20, horizon: int = 300
) -> Iterator[Obs]:
    """Full-batch GD on two moons; yields an Evaluator every ``every`` steps."""
    p = MOONS
    lr = 0.5 if variant == "healthy" else 0.005
    n, h = p.n_train, p.hidden
    x, labels = make_moons(n, rng)
    w1 = rng.standard_normal((2, h))
    b1 = np.zeros(h)
    w2 = rng.standard_normal(h) / np.sqrt(h)
    b2 = 0.0
    eval_rng = np.random.default_rng(rng.integers(2**63))
    point_cost = p.eval_cost / p.n_test  # 8 steps per 2000 points
    since = 0
    for step in range(1, horizon + 1):
        hdn = np.tanh(x @ w1 + b1)
        prob = 1.0 / (1.0 + np.exp(-(hdn @ w2 + b2)))
        g = (prob - labels) / n
        gh = np.outer(g, w2) * (1.0 - hdn**2)
        w2 = w2 - lr * (hdn.T @ g)
        b2 = b2 - lr * g.sum()
        w1 = w1 - lr * (x.T @ gh)
        b1 = b1 - lr * gh.sum(axis=0)
        since += 1
        if step % every == 0 or step == horizon:
            yield Obs(step, float(since), None, Evaluator((w1, b1, w2, b2), eval_rng, point_cost))
            since = 0


ONLINE = dict(B=32, hidden=16, horizon=600, lr_healthy=0.5, lr_broken=0.01)


def online_moons_stream(
    rng: np.random.Generator,
    variant: str = "healthy",
    horizon: int = ONLINE["horizon"],
    every: int = 0,
    keep_models: bool = False,
) -> Iterator[Obs]:
    """Minibatch SGD on fresh two-moons data (one pass, streaming).

    Every step yields ``Obs(step, 1, None, payload)`` with ``payload`` a dict:
    ``"preq"`` -- 0/1 correctness of the step's minibatch under the weights
    *before* the update (prequential); if ``every`` > 0, ``"eval"`` -- an
    Evaluator of the *updated* weights every ``every`` steps (held-out
    evaluation; a point costs 1 / (3 B) steps); if ``keep_models``,
    ``"model_before"`` -- the weights that scored the minibatch.
    """
    B, h = ONLINE["B"], ONLINE["hidden"]
    lr = ONLINE["lr_healthy"] if variant == "healthy" else ONLINE["lr_broken"]
    w1 = rng.standard_normal((2, h))
    b1 = np.zeros(h)
    w2 = rng.standard_normal(h) / np.sqrt(h)
    b2 = 0.0
    eval_rng = np.random.default_rng(rng.integers(2**63))
    for step in range(1, horizon + 1):
        x, lab = make_moons(B, rng)
        hd = np.tanh(x @ w1 + b1)
        pr = 1.0 / (1.0 + np.exp(-(hd @ w2 + b2)))
        payload = {"preq": ((pr > 0.5) == lab).astype(np.float64)}
        if keep_models:
            payload["model_before"] = (w1, b1, w2, b2)
        g = (pr - lab) / B
        gh = np.outer(g, w2) * (1.0 - hd**2)
        w2 = w2 - lr * (hd.T @ g)
        b2 = b2 - lr * g.sum()
        w1 = w1 - lr * (x.T @ gh)
        b1 = b1 - lr * gh.sum(axis=0)
        if every and step % every == 0:
            payload["eval"] = Evaluator((w1, b1, w2, b2), eval_rng, 1.0 / (3 * B))
        yield Obs(step, 1.0, None, payload)


def check_streams() -> None:
    """linreg_stream reproduces LinRegSGD.run's checkpoint metrics exactly."""
    for v in ("healthy", "broken"):
        for s in range(5):
            ref = LINREG.run(np.random.default_rng(s), v)
            vals = {o.step: o.value for o in linreg_stream(np.random.default_rng(s), v)}
            got = np.array([vals[c] for c in ref.checkpoints])
            assert np.array_equal(got, ref.metric), (v, s)
    print("linreg_stream matches problems.LinRegSGD bit for bit")


if __name__ == "__main__":
    check_streams()
