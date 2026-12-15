"""Input-replayable copies of the shared problems.

``problems.py`` draws every random input from one generator inside ``run``.
Variance reduction needs the inputs as objects: to evaluate a control
variate on them, to rerun the procedure on transformed inputs (antithetic,
common random numbers), or to hold one group of inputs fixed while
resampling the others (nested Monte Carlo, variance decomposition).

Each class here splits ``run`` into

* ``draw(rng)``  -- the random inputs, drawn in exactly the order
  ``problems.py`` draws them, so ``final(draw(rng))`` equals
  ``Problem.sample(rng)`` bit for bit (checked by ``python vr_problems.py``);
* ``final(inp, **code)`` -- the deterministic procedure, with keyword
  arguments describing the *code* (learning rate, bug switches, ...), so
  the same inputs can be pushed through two versions of the code.

Nothing here changes the law of a replicate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from problems import PROBLEMS, make_moons  # noqa: E402

# ---------------------------------------------------------------------------
# Moons
# ---------------------------------------------------------------------------


class Moons:
    name = "moons_mlp"
    n_train, hidden, n_test = 256, 16, 2000
    steps = 300
    claim = PROBLEMS["moons_mlp"].claim

    def draw(self, rng, n_test=None):
        n_test = self.n_test if n_test is None else n_test
        x, labels = make_moons(self.n_train, rng)
        w1 = rng.standard_normal((2, self.hidden))
        w2 = rng.standard_normal(self.hidden) / np.sqrt(self.hidden)
        xt, lt = make_moons(n_test, rng)
        return dict(x=x, labels=labels, w1=w1, w2=w2, xt=xt, lt=lt)

    def train(self, inp, lr=0.5, steps=None, dtype=np.float64):
        steps = self.steps if steps is None else steps
        x, labels = inp["x"].astype(dtype), inp["labels"]
        n = len(x)
        w1 = inp["w1"].astype(dtype)
        w2 = inp["w2"].astype(dtype)
        b1 = np.zeros(self.hidden, dtype)
        b2 = dtype(0.0)
        for _ in range(steps):
            hdn = np.tanh(x @ w1 + b1)
            prob = 1.0 / (1.0 + np.exp(-(hdn @ w2 + b2)))
            g = (prob - labels) / n
            gh = np.outer(g, w2) * (1.0 - hdn**2)
            w2 = w2 - lr * (hdn.T @ g)
            b2 = b2 - lr * g.sum()
            w1 = w1 - lr * (x.T @ gh)
            b1 = b1 - lr * gh.sum(axis=0)
        return (w1, b1, w2, b2)

    @staticmethod
    def predict(weights, xt):
        w1, b1, w2, b2 = weights
        return (np.tanh(xt @ w1 + b1) @ w2 + b2) > 0.0

    def accuracy(self, weights, xt, lt):
        return float(np.mean(self.predict(weights, xt) == lt))

    def final(self, inp, variant="healthy", lr=None, dtype=np.float64):
        if lr is None:
            lr = 0.5 if variant == "healthy" else 0.005
        weights = self.train(inp, lr=lr, dtype=dtype)
        return self.accuracy(weights, inp["xt"], inp["lt"])


# ---------------------------------------------------------------------------
# Linear regression SGD
# ---------------------------------------------------------------------------


class LinReg:
    name = "linreg_sgd"
    d, batch, lr, noise, steps = 20, 8, 0.02, 1.0, 800
    claim = PROBLEMS["linreg_sgd"].claim

    def __init__(self):
        self.w_star = np.linspace(-1.0, 1.0, self.d)
        self.norm = float(self.w_star @ self.w_star)

    def draw(self, rng):
        xs = np.empty((self.steps, self.batch, self.d))
        eps = np.empty((self.steps, self.batch))
        for t in range(self.steps):  # same interleaving as problems.py
            xs[t] = rng.standard_normal((self.batch, self.d))
            eps[t] = self.noise * rng.standard_normal(self.batch)
        return dict(x=xs, eps=eps)

    def final(self, inp, variant="healthy", lr=None, decay=None):
        lr = self.lr if lr is None else lr
        if decay is None:
            decay = 0.0 if variant == "healthy" else 0.3
        ws, B = self.w_star, self.batch
        w = np.zeros(self.d)
        for x, eps in zip(inp["x"], inp["eps"], strict=True):
            y = x @ ws + eps
            grad = x.T @ (y - x @ w) / B
            if decay:
                grad = grad - decay * w
            w = w + lr * grad
        diff = w - ws
        return min(1.0, float(diff @ diff) / self.norm)

    # A linearised surrogate of SGD evaluated on the same inputs: replace the
    # random contraction (I - lr x^T x / B) by its mean (1 - lr) I.  Only the
    # noise-driven part of the error survives (the bias part has contracted
    # by (1 - lr)^800 ~ 1e-7).  Its mean is known in closed form.
    def surrogate(self, inp):
        a = 1.0 - self.lr
        T = self.steps
        weights = a ** np.arange(T - 1, -1, -1)  # a^(T-1-t)
        drive = np.einsum("tbd,tb->td", inp["x"], inp["eps"])  # x_t^T eps_t
        e = (self.lr / self.batch) * (weights[:, None] * drive).sum(axis=0)
        return float(e @ e) / self.norm

    def surrogate_mean(self):
        a = 1.0 - self.lr
        T = self.steps
        geo = (1.0 - a ** (2 * T)) / (1.0 - a * a)
        return (self.lr**2 / self.batch) * self.d * self.noise**2 * geo / self.norm


# ---------------------------------------------------------------------------
# Metropolis
# ---------------------------------------------------------------------------


def _logp(x):
    a = -0.5 * ((x + 1.0) / 0.6) ** 2
    b = -0.5 * ((x - 2.0) / 0.6) ** 2
    return np.logaddexp(a, b)


class Metropolis:
    name = "metropolis_mean"
    steps, step_size, x0 = 8000, 1.5, -3.0
    claim = PROBLEMS["metropolis_mean"].claim

    def draw(self, rng):
        z = rng.standard_normal(self.steps)
        u = rng.uniform(size=self.steps)
        return dict(z=z, u=u)

    def chain(self, inp, variant="healthy", step_size=None, drift=None):
        """Return (states, proposals, acceptance probabilities)."""
        step_size = self.step_size if step_size is None else step_size
        if drift is None:
            drift = 0.0 if variant == "healthy" else 0.25
        props = step_size * inp["z"] + drift
        logu = np.log(inp["u"])
        x, lp = self.x0, float(_logp(self.x0))
        xs = np.empty(self.steps)
        ys = np.empty(self.steps)
        acc = np.empty(self.steps)
        prev = np.empty(self.steps)
        for t in range(self.steps):
            xn = x + props[t]
            lpn = float(_logp(xn))
            prev[t] = x
            ys[t] = xn
            acc[t] = min(1.0, np.exp(min(0.0, lpn - lp)))
            if logu[t] < lpn - lp:
                x, lp = xn, lpn
            xs[t] = x
        return xs, ys, acc, prev

    def stats(self, inp, variant="healthy", **code):
        xs, ys, acc, prev = self.chain(inp, variant, **code)
        burn = self.steps // 10
        plain = float(np.clip(xs[burn:].mean(), -4.0, 5.0))
        # Rao-Blackwellised over the accept/reject uniform: E[x_t | x_{t-1}, y_t].
        rb_terms = acc * ys + (1.0 - acc) * prev
        rb = float(np.clip(rb_terms[burn:].mean(), -4.0, 5.0))
        right = float(np.mean(xs[burn:] > 0.5))  # NOT an input function (see NOTES)
        return dict(final=plain, rb=rb, right_frac=right)

    def final(self, inp, variant="healthy", **code):
        return self.stats(inp, variant, **code)["final"]


VR = {p.name: p for p in (Moons(), LinReg(), Metropolis())}


if __name__ == "__main__":
    # Bit-for-bit agreement with problems.py.
    for name, vp in VR.items():
        prob = PROBLEMS[name]
        for variant in ("healthy", "broken"):
            for seed in range(3):
                a = prob.sample(np.random.default_rng(seed), variant)
                b = vp.final(vp.draw(np.random.default_rng(seed)), variant)
                assert a == b, (name, variant, seed, a, b)
    lr = LinReg()
    print("replay matches problems.py; linreg surrogate mean", lr.surrogate_mean())
