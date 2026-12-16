"""Example: unit-testing a neural-network training procedure.

Training is random twice over -- the weights are initialised at random and
the data are a random draw -- so "the trained model is accurate" is a claim
about a distribution, and a single training run can neither confirm nor
refute it.  This file shows the two claims worth testing and how to state
each one so that it costs as few training runs as possible.

1. ``test_training_reaches_accuracy`` (and its ``..._known_spread`` variant)
   -- *the training procedure works*: across initialisations and datasets,
   the expected held-out accuracy is at least 90%.  One sample = one complete
   training run.

   ``test_training_reaches_accuracy_fingerprinted`` is the first claim with
   a fingerprint: once the full test has passed and its fingerprint is
   stored, the test passes after one training run for as long as the code
   computes exactly what it computed then.

2. ``TestTrainedModel`` -- *this trained model is accurate*: a model trained
   once (in a fixture) classifies fresh examples correctly at least 90% of
   the time.  One sample = one prediction, so samples are cheap.

The network is a small NumPy MLP so that the example runs in a second or two
without a deep-learning framework; nothing else changes when ``train`` is a
PyTorch or JAX training loop that takes minutes.

Run with::

    pytest examples/test_training.py -v
"""

import numpy as np
import pytest

from pytest_stochastic import stochastic_test

# -- A tiny classification problem and a tiny network --------------------------


def make_moons(n, rng, noise=0.15):
    """Two interleaved half-circles: not linearly separable."""
    labels = rng.integers(0, 2, size=n)
    angle = rng.uniform(0.0, np.pi, size=n)
    x = np.where(labels == 0, np.cos(angle), 1.0 - np.cos(angle))
    y = np.where(labels == 0, np.sin(angle), 0.5 - np.sin(angle))
    points = np.stack([x, y], axis=1) + noise * rng.standard_normal((n, 2))
    return points, labels


def train(rng, n_train=256, hidden=16, steps=300, lr=0.5):
    """Train a one-hidden-layer tanh network by full-batch gradient descent.

    All randomness -- the training set and the initial weights -- comes from
    *rng*, so every call is an independent run of the whole procedure.
    """
    x, labels = make_moons(n_train, rng)
    w1 = rng.standard_normal((2, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.standard_normal(hidden) / np.sqrt(hidden)
    b2 = 0.0
    for _ in range(steps):
        h = np.tanh(x @ w1 + b1)
        prob = 1.0 / (1.0 + np.exp(-(h @ w2 + b2)))
        grad_logit = (prob - labels) / n_train
        grad_h = np.outer(grad_logit, w2) * (1.0 - h**2)
        w2 -= lr * (h.T @ grad_logit)
        b2 -= lr * grad_logit.sum()
        w1 -= lr * (x.T @ grad_h)
        b1 -= lr * grad_h.sum(axis=0)
    return w1, b1, w2, b2


def predict_proba(model, x):
    w1, b1, w2, b2 = model
    return 1.0 / (1.0 + np.exp(-(np.tanh(x @ w1 + b1) @ w2 + b2)))


def predict(model, x):
    return (predict_proba(model, x) > 0.5).astype(int)


def accuracy(model, rng, n_test=2000):
    x, labels = make_moons(n_test, rng)
    return float(np.mean(predict(model, x) == labels))


# -- Claim 1: the training procedure works -------------------------------------
# Each sample is a full training run, so the sample count is the whole cost.
#
# * ``bounds=(0, 1)`` is all we honestly know about an accuracy -- and it is
#   enough: evidence is accumulated by a betting martingale that adapts to
#   the (small) run-to-run variance by itself.
# * ``side="greater"``: a model that is *better* than claimed is not a bug.
# * ``expected=0.90, atol=0.03``: the test passes procedures whose expected
#   accuracy is at least 90% and catches those at or below 84%
#   (= expected - 2 * atol).  A healthy run of this network scores about 95%.
# * ``failure_prob`` bounds how often a correct procedure fails the test
#   (CI flakiness); ``miss_prob`` bounds how often a broken one slips
#   through.  The number of training runs a *passing* test needs is governed
#   by ``miss_prob``, so that is where an expensive test buys its speed.
#
# With these settings the test stops after about 45 training runs.  The
# fixed-sample-size test for the same claim needs 4,889 (10,234 with
# Hoeffding's inequality).  A broken procedure -- say a learning rate so
# small that accuracy stalls near 70% -- is caught in about 20 runs.
@stochastic_test(
    expected=0.90,
    atol=0.03,
    bounds=(0.0, 1.0),
    side="greater",
    failure_prob=1e-8,
    miss_prob=1e-2,
)
def test_training_reaches_accuracy(rng):
    model = train(rng)
    return accuracy(model, rng)


# Bounds alone must allow for a procedure that usually works but collapses
# to 0% every so often, and ruling that out takes a few dozen runs whatever
# the method.  If you can vouch for the run-to-run spread -- here: the
# standard deviation of the accuracy across runs is at most 5 points (it is
# really about 1.6) -- declare it, and the same claim is settled in about
# 6 training runs.  The guarantees then hold provided the declared variance
# bound is true, so leave yourself a comfortable margin.
@stochastic_test(
    expected=0.90,
    atol=0.03,
    bounds=(0.0, 1.0),
    variance=0.05**2,
    side="greater",
    failure_prob=1e-8,
    miss_prob=1e-2,
)
def test_training_reaches_accuracy_known_spread(rng):
    model = train(rng)
    return accuracy(model, rng)


# A fingerprint skips the training runs while nothing has changed.  Run
# ``pytest --stochastic-update-fingerprints`` once: the full test runs and,
# when it passes, the weights trained on a fixed seed (and the accuracy) are
# stored in .stochastic-fingerprints.json.  From then on the test trains once
# on that seed and passes if the result matches; if anything differs, the
# full test runs.
@stochastic_test(
    expected=0.90,
    atol=0.03,
    bounds=(0.0, 1.0),
    side="greater",
    failure_prob=1e-8,
    miss_prob=1e-2,
    fingerprint=True,
)
def test_training_reaches_accuracy_fingerprinted(rng, fingerprint):
    model = train(rng)
    fingerprint(weights=model)
    return accuracy(model, rng)


# -- Claim 2: this trained model is accurate -----------------------------------
# Train once, then test the model on fresh examples.  The fixture is created
# a single time; the stochastic test calls the method once per sample with
# the same model.  Each sample is the 0/1 correctness of one prediction, so
# a few hundred samples cost less than a single training run.
class TestTrainedModel:
    @pytest.fixture(scope="class")
    def model(self):
        return train(np.random.default_rng(2024))

    @stochastic_test(
        expected=0.90,
        atol=0.03,
        bounds=(0.0, 1.0),
        side="greater",
    )
    def test_accuracy_on_fresh_examples(self, model, rng):
        x, label = make_moons(1, rng)
        return float(predict(model, x)[0] == label[0])

    # The same claim about a continuous metric: mean squared distance of the
    # predicted probability from the label (the Brier score) is at most 0.08.
    @stochastic_test(
        expected=0.08,
        atol=0.02,
        bounds=(0.0, 1.0),
        side="less",
    )
    def test_brier_score_on_fresh_examples(self, model, rng):
        x, label = make_moons(1, rng)
        return float((predict_proba(model, x)[0] - label[0]) ** 2)
