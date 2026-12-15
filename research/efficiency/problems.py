"""Shared benchmark problems for the efficiency investigation.

Every problem is an iterative stochastic procedure whose final output is the
test statistic, plus the intermediate information a real procedure produces
for free.  One call of ``run`` is one independent replicate (one "training
run"); all randomness comes from the ``rng`` argument.

A ``Trace`` records

* ``metric[k]``  -- the test statistic evaluated at ``checkpoints[k]``
  (``metric[-1]`` is the statistic the claim is about),
* ``curve``      -- the per-step training loss (minibatch / full-batch),
* ``aux``        -- scalar functions of the *random inputs* (data, init)
  whose expectations are known exactly; they are listed with their means
  in ``Problem.aux_means`` (candidate control variates),
* ``extras``     -- anything else observable (weights, norms, ...),
* ``cost``       -- work actually done, in procedure steps.

``run(rng, horizon=h)`` stops the procedure after ``h`` steps (``h`` must be
a checkpoint) and returns only the checkpoints up to ``h``: this is how a
multi-fidelity scheme runs a cheap, truncated replicate.  Truncated and full
replicates of the same ``rng`` state share their random inputs up to ``h``
(the procedure consumes randomness step by step, data and init first), so
``run(rng_copy, horizon=h).metric`` equals the first entries of the full
run's ``metric``.

Variants: ``"healthy"`` satisfies the claim; ``"broken"`` violates it by
more than ``2 * atol`` (a realistic bug).  ``Problem.claim`` holds the
``stochastic_test`` arguments.

Cost unit: one procedure step (one gradient step / one MCMC iteration),
plus evaluation cost counted as ``eval_cost`` steps per checkpoint.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trace:
    checkpoints: np.ndarray
    metric: np.ndarray
    curve: np.ndarray
    aux: dict[str, float]
    extras: dict[str, object] = field(default_factory=dict)
    cost: float = 0.0

    @property
    def final(self) -> float:
        return float(self.metric[-1])


class Problem:
    name: str
    claim: dict
    checkpoints: tuple[int, ...]
    aux_means: dict[str, float]
    eval_cost: float = 0.0

    @property
    def horizon(self) -> int:
        return self.checkpoints[-1]

    def run(
        self, rng: np.random.Generator, variant: str = "healthy", horizon: int | None = None
    ) -> Trace:
        raise NotImplementedError

    def sample(self, rng: np.random.Generator, variant: str = "healthy") -> float:
        """The plain test function: one full replicate -> final statistic."""
        return self.run(rng, variant).final


# ---------------------------------------------------------------------------
# 1. Two-moons MLP (the docs' canonical example, instrumented)
# ---------------------------------------------------------------------------


def make_moons(n, rng, noise=0.15):
    labels = rng.integers(0, 2, size=n)
    angle = rng.uniform(0.0, np.pi, size=n)
    x = np.where(labels == 0, np.cos(angle), 1.0 - np.cos(angle))
    y = np.where(labels == 0, np.sin(angle), 0.5 - np.sin(angle))
    points = np.stack([x, y], axis=1) + noise * rng.standard_normal((n, 2))
    return points, labels


class MoonsMLP(Problem):
    """Full-batch GD on a 1-hidden-layer tanh net; metric = held-out accuracy.

    Claim (as in examples/test_training.py): E[accuracy] >= 0.90, atol 0.03,
    bounds (0, 1).  Healthy runs score ~0.95.  ``broken`` uses lr = 0.005
    (accuracy stalls near 83%).
    """

    name = "moons_mlp"
    claim = dict(
        expected=0.90,
        atol=0.03,
        bounds=(0.0, 1.0),
        side="greater",
        failure_prob=1e-8,
        miss_prob=1e-2,
    )
    checkpoints = (10, 20, 40, 75, 150, 300)
    n_train, hidden, n_test = 256, 16, 2000
    eval_cost = 8.0  # evaluating 2000 points ~ 8 full-batch steps on 256
    aux_means = {
        "label_frac": 0.5,  # fraction of class-1 labels in the training set
        "w1_sq": 1.0,  # mean of squared first-layer init weights
        "w2_sq": 1.0 / 16,  # mean of squared second-layer init weights
        "test_label_frac": 0.5,  # fraction of class-1 labels in the test set
    }

    def run(self, rng, variant="healthy", horizon=None):
        horizon = self.horizon if horizon is None else horizon
        lr = 0.5 if variant == "healthy" else 0.005
        n, h = self.n_train, self.hidden
        x, labels = make_moons(n, rng)
        w1 = rng.standard_normal((2, h))
        b1 = np.zeros(h)
        w2 = rng.standard_normal(h) / np.sqrt(h)
        b2 = 0.0
        # The test set is drawn up front so truncated runs share it.
        xt, lt = make_moons(self.n_test, rng)
        aux = {
            "label_frac": float(labels.mean()),
            "w1_sq": float(np.mean(w1**2)),
            "w2_sq": float(np.mean(w2**2)),
            "test_label_frac": float(lt.mean()),
        }
        ck = [c for c in self.checkpoints if c <= horizon]
        metric, curve = [], []
        for step in range(1, horizon + 1):
            hdn = np.tanh(x @ w1 + b1)
            prob = 1.0 / (1.0 + np.exp(-(hdn @ w2 + b2)))
            curve.append(
                float(
                    -np.mean(
                        labels * np.log(prob + 1e-12) + (1 - labels) * np.log(1 - prob + 1e-12)
                    )
                )
            )
            g = (prob - labels) / n
            gh = np.outer(g, w2) * (1.0 - hdn**2)
            w2 = w2 - lr * (hdn.T @ g)
            b2 = b2 - lr * g.sum()
            w1 = w1 - lr * (x.T @ gh)
            b1 = b1 - lr * gh.sum(axis=0)
            if step in ck:
                pt = 1.0 / (1.0 + np.exp(-(np.tanh(xt @ w1 + b1) @ w2 + b2)))
                metric.append(float(np.mean((pt > 0.5) == lt)))
        return Trace(
            np.array(ck),
            np.array(metric),
            np.array(curve),
            aux,
            {"weights": (w1, b1, w2, b2)},
            cost=horizon + self.eval_cost * len(ck),
        )


# ---------------------------------------------------------------------------
# 2. Minibatch SGD on linear regression: converges to a KNOWN solution
# ---------------------------------------------------------------------------


class LinRegSGD(Problem):
    """Minibatch SGD (streaming data) on y = x.w* + noise, d = 20.

    Metric: relative squared distance to the known solution,
    min(1, ||w_T - w*||^2 / ||w*||^2) (the population excess risk up to a
    constant, since Cov(x) = I).  Claim: E[metric] <= 0.02, atol 0.01,
    bounds (0, 1), side "less".  Healthy runs reach ~0.003.  ``broken``
    applies weight decay 0.3 by mistake (shrinks w towards 0; relative
    error ~0.05).
    """

    name = "linreg_sgd"
    claim = dict(
        expected=0.02, atol=0.01, bounds=(0.0, 1.0), side="less", failure_prob=1e-8, miss_prob=1e-2
    )
    checkpoints = (25, 50, 100, 200, 400, 800)
    d, batch, lr, noise = 20, 8, 0.02, 1.0
    eval_cost = 0.0
    aux_means: dict[str, float] = {}  # set in __init__

    def __init__(self):
        self.w_star = np.linspace(-1.0, 1.0, self.d)
        self.aux_means = {"noise_sq_mean": self.noise**2, "x_sq_mean": 1.0}

    def run(self, rng, variant="healthy", horizon=None):
        horizon = self.horizon if horizon is None else horizon
        d, B = self.d, self.batch
        w = np.zeros(d)
        ws = self.w_star
        norm = float(ws @ ws)
        ck = [c for c in self.checkpoints if c <= horizon]
        metric, curve = [], []
        noise_sq, x_sq = 0.0, 0.0
        for step in range(1, horizon + 1):
            x = rng.standard_normal((B, d))
            eps = self.noise * rng.standard_normal(B)
            y = x @ ws + eps
            noise_sq += float(np.mean(eps**2))
            x_sq += float(np.mean(x**2))
            r = y - x @ w
            curve.append(float(np.mean(r**2)))
            grad = x.T @ r / B
            if variant == "broken":
                grad = grad - 0.3 * w
            w = w + self.lr * grad
            if step in ck:
                diff = w - ws
                metric.append(min(1.0, float(diff @ diff) / norm))
        aux = {"noise_sq_mean": noise_sq / horizon, "x_sq_mean": x_sq / horizon}
        return Trace(
            np.array(ck), np.array(metric), np.array(curve), aux, {"w": w}, cost=float(horizon)
        )


# ---------------------------------------------------------------------------
# 3. Random-walk Metropolis: an MCMC estimate of a known posterior mean
# ---------------------------------------------------------------------------


class MetropolisMean(Problem):
    """RWM on a two-component Gaussian mixture with known mean 0.5.

    Target: 0.5 N(-1, 0.6^2) + 0.5 N(2, 0.6^2) (mean 0.5), started at -3.
    Metric: chain average of x_t after burn-in of 10%, clipped to [-4, 5].
    Claim: E[estimate] == 0.5, atol 0.15, two-sided, bounds (-4, 5).
    ``broken``: the proposal is asymmetric (drift +0.25) but the acceptance
    ratio ignores it, biasing the chain.
    """

    name = "metropolis_mean"
    claim = dict(
        expected=0.5,
        atol=0.15,
        bounds=(-4.0, 5.0),
        side="two-sided",
        failure_prob=1e-8,
        miss_prob=1e-2,
    )
    checkpoints = (250, 500, 1000, 2000, 4000, 8000)
    eval_cost = 0.0
    aux_means: dict[str, float] = {}
    step_size = 1.5

    @staticmethod
    def logp(x):
        a = -0.5 * ((x + 1.0) / 0.6) ** 2
        b = -0.5 * ((x - 2.0) / 0.6) ** 2
        return np.logaddexp(a, b)

    def run(self, rng, variant="healthy", horizon=None):
        horizon = self.horizon if horizon is None else horizon
        drift = 0.0 if variant == "healthy" else 0.25
        props = self.step_size * rng.standard_normal(horizon) + drift
        us = np.log(rng.uniform(size=horizon))
        x = -3.0
        lp = self.logp(x)
        xs = np.empty(horizon)
        accepted = 0
        for t in range(horizon):
            xn = x + props[t]
            lpn = self.logp(xn)
            if us[t] < lpn - lp:
                x, lp = xn, lpn
                accepted += 1
            xs[t] = x
        ck = [c for c in self.checkpoints if c <= horizon]
        metric = []
        for c in ck:
            burn = c // 10
            metric.append(float(np.clip(xs[burn:c].mean(), -4.0, 5.0)))
        # aux: mean proposal increment; known mean 0 for the healthy sampler
        aux = {"prop_mean": float(props[:horizon].mean())}
        return Trace(
            np.array(ck),
            np.array(metric),
            xs,
            aux,
            {"accept_rate": accepted / horizon},
            cost=float(horizon),
        )

    def __init__(self):
        self.aux_means = {"prop_mean": 0.0}


PROBLEMS = {p.name: p for p in (MoonsMLP(), LinRegSGD(), MetropolisMean())}


def coupled_runs(problem: Problem, rng: np.random.Generator, horizons, variant="healthy"):
    """Run the same replicate truncated at several horizons (for checking coupling)."""
    state = copy.deepcopy(rng.bit_generator.state)
    out = []
    for h in horizons:
        r = np.random.default_rng()
        r.bit_generator.state = copy.deepcopy(state)
        out.append(problem.run(r, variant, horizon=h))
    return out
