# Testing ML training

Training a model is random twice over, in the initial weights and in the data, so "the trained model is accurate" is a claim about a distribution. One training run can't confirm or refute it. `assert accuracy > 0.9` on a single seed is either flaky or has a threshold so slack that it catches nothing.

You can state such a claim as a stochastic test, but each sample is then a training run, and you'll need tens of them. This page is about keeping that number as small as it can be, and about what's left when it's still too many.

The complete code is in [`examples/test_training.py`](https://github.com/ddimmery/pytest-stochastic/blob/main/examples/test_training.py). It uses a small NumPy network so that it runs in a second. Nothing changes when `train` is a PyTorch or JAX loop that takes minutes.

## Two different claims

Decide first what the test is about.

| | Claim | One sample is | Cost |
|---|---|---|---|
| The procedure | "Training reaches at least 90% accuracy in expectation, across seeds and datasets." | one complete training run | tens of training runs |
| A model | "This trained model is at least 90% accurate on fresh data." | one prediction | one training run plus a few hundred predictions |

The first catches bugs in the training code, including seed-dependent ones like a bad initialisation scheme or a learning rate at the edge of stability. The second is the right test for a model artifact, or when one training run is all you can afford.

## Testing the training procedure

```python
from pytest_stochastic import stochastic_test

@stochastic_test(
    expected=0.90,        # claim: expected held-out accuracy is at least 90% ...
    atol=0.03,            # ... and a procedure at or below 84% must be caught
    bounds=(0.0, 1.0),    # all that's certain about an accuracy; checked on every sample
    side="greater",       # doing better than claimed is not a bug
    failure_prob=1e-8,    # a healthy procedure essentially never fails CI
    miss_prob=1e-2,       # a broken one passes any one run at most 1% of the time
)
def test_training_reaches_accuracy(rng):
    model = train(rng)
    return accuracy(model, rng)
```

Each call trains from scratch and returns the held-out accuracy. Healthy runs of the example network score about 95%, well clear of the 90% claimed. Leave that kind of room between what you expect to see and what you claim.

```
examples/test_training.py::test_training_reaches_accuracy PASSED [sequential, n=44/5081, observed=0.947341]
```

The verdict took 44 training runs. A fixed-sample-size test of the same claim at the same `failure_prob` needs 4,889, or 10,234 with Hoeffding's inequality. A broken procedure fails quickly too: with the learning rate set so low that accuracy stalls around 70%, the test fails after about 20 runs. The evidence is checked after every run, so the test never starts one it doesn't need.

### How many runs will it take?

For a passing test, that depends on `miss_prob` and on the gap between the accuracy you observe and the level you want ruled out. For the example (accuracy about 0.95, with a standard deviation of 0.016 between runs):

| Declaration | `miss_prob` | Training runs |
|---|---|--:|
| `expected=0.90, atol=0.03` | `1e-3` | ~63 |
| `expected=0.90, atol=0.03` | `1e-2` | ~44 |
| `expected=0.90, atol=0.03` | `0.05` | ~30 |
| `expected=0.85, atol=0.05` | `1e-2` | ~23 |
| `expected=0.90, atol=0.03`, `variance=0.05**2` | `1e-2` | ~6 |
| `expected=0.90, atol=0.03`, `variance=0.05**2` | `1e-3` | ~8 |

Why doesn't the first row stop after five runs, when every one of them scored about 95%? Because `bounds=(0, 1)` alone allows for a procedure that scores 95% most of the time and collapses to 0% on one seed in eight, and that procedure does have an expected accuracy below 84%. Five good runs are no evidence against it. About forty are. No valid test can do better with this information[^limit].

[^limit]: To reject "the mean is at most $m$" at level $\beta$ from samples that all equal $x$, any valid test needs at least $\ln(1/\beta)/\ln(x/m)$ samples of a $[0, 1]$-valued variable, since the distribution putting mass $m/x$ on $x$ and the rest on 0 has mean $m$ and produces that data with probability $(m/x)^n$. Here that is 38 runs at $\beta = 10^{-2}$; the test needs about 44.

### Declaring the run-to-run variance

If occasional collapse isn't a realistic failure for your procedure, or better, if you've measured the spread across seeds, say so:

```python
@stochastic_test(
    expected=0.90,
    atol=0.03,
    bounds=(0.0, 1.0),
    variance=0.05**2,     # s.d. of accuracy across runs is at most 5 points
    side="greater",
    failure_prob=1e-8,
    miss_prob=1e-2,
)
def test_training_reaches_accuracy_known_spread(rng):
    model = train(rng)
    return accuracy(model, rng)
```

```
examples/test_training.py::test_training_reaches_accuracy_known_spread PASSED [sequential, n=6/145, observed=0.945917]
```

Six training runs. The guarantees now hold only if the variance bound is true, and unlike `bounds` it can't be checked sample by sample, so leave a comfortable margin over what you've observed. Here the true standard deviation is about 1.6 points against a declared 5.

### Making each run an independent sample

The guarantees assume that the calls are independent draws from one distribution. Three things to get right:

- Derive all randomness from `rng`. Seed your framework from it (`torch.manual_seed(int(rng.integers(2**63)))`, `jax.random.PRNGKey(int(rng.integers(2**32)))`) so that every call trains with a fresh seed and a failure can be reproduced from the reported one. A training function with a hard-coded seed returns the same value every time, and the test would "certify" that one number.
- Draw fresh data if the claim is about the data distribution. If every call trains on the same fixed dataset, the test is about the randomness of initialisation and optimisation given that dataset. That's often what you want. Just know which claim you're making.
- Return a bounded metric: accuracy, AUC, an error rate, a loss clipped to a known range. An unbounded loss needs a `variance` or `moment_bound` declaration instead.

## Testing a trained model

When the thing under test is one model, train it once in a fixture and sample predictions:

```python
import numpy as np
import pytest

class TestTrainedModel:
    @pytest.fixture(scope="class")
    def model(self):
        return train(np.random.default_rng(2024))

    @stochastic_test(expected=0.90, atol=0.03, bounds=(0.0, 1.0), side="greater")
    def test_accuracy_on_fresh_examples(self, model, rng):
        x, label = make_moons(1, rng)
        return float(predict(model, x)[0] == label[0])
```

```
examples/test_training.py::TestTrainedModel::test_accuracy_on_fresh_examples PASSED [sequential, n=166/5081, observed=0.945783]
```

The fixture is built once. Each sample is whether one prediction on a freshly drawn example was right, so 166 samples cost far less than one training run. The claim is about this model. The test says nothing about what another seed would have produced.

The same pattern works for any per-example metric with a known range, such as the squared error of a probability, a clipped loss or a calibration gap:

```python
    @stochastic_test(expected=0.08, atol=0.02, bounds=(0.0, 1.0), side="less")
    def test_brier_score_on_fresh_examples(self, model, rng):
        x, label = make_moons(1, rng)
        return float((predict_proba(model, x)[0] - label[0]) ** 2)
```

!!! note "Sampling from a finite test set"

    If you can't generate fresh examples, draw them uniformly *with replacement* from a held-out set: `i = rng.integers(len(test_set))`. The samples are then independent draws whose mean is the model's accuracy on that test set, and that is the quantity the test certifies.

## When it's still too expensive

Tens of training runs is a real cost. If one run takes seconds, 44 of them make a slow test. If one takes hours, nobody will run it.

The options, best first: raise `miss_prob` and widen the tolerance as far as you can accept (the [table above](#how-many-runs-will-it-take) shows what that buys), declare the run-to-run variance if you've measured it, or test a trained model instead of the procedure.

Most commits don't touch the training code at all. A [fingerprint](fingerprints.md) lets those pass after one training run: the test trains on a fixed seed and passes if the weights come out exactly as they did when the full test last passed. Any difference runs the full test.

If none of that fits the budget, you'll end up fixing a seed and asserting on the result. That's a reasonable thing to do as long as you know what it tests, which is one draw. It tells you the code still produces what it produced last time. It doesn't tell you the procedure reaches the accuracy in expectation, and it can start failing after any change that shifts the random stream, bug or not.
