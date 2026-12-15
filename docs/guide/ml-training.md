# Testing ML training

Training a model is random twice over &mdash; in the initial weights and in the data &mdash; so "the trained model is accurate" is a claim about a distribution. A single training run can neither confirm nor refute it: `assert accuracy > 0.9` on one seed is either flaky, or made safe by a threshold so slack that it no longer catches regressions.

This page shows how to state such claims as stochastic tests that are sound and cost as few training runs as possible, and what is left when even that is too many. The complete, runnable code is in [`examples/test_training.py`](https://github.com/ddimmery/pytest-stochastic/blob/main/examples/test_training.py); it uses a small NumPy network so that it runs in a second, but nothing changes when `train` is a PyTorch or JAX loop that takes minutes.

## Two different claims

Decide first what the test is about.

| | Claim | One sample is | Cost |
|---|---|---|---|
| **The procedure** | "Training reaches at least 90% accuracy in expectation, across seeds and datasets." | one complete training run | tens of training runs |
| **A model** | "*This* trained model is at least 90% accurate on fresh data." | one prediction | one training run plus a few hundred predictions |

The first catches bugs in the training code, including seed-dependent ones (a bad initialisation scheme, a learning rate at the edge of stability). The second is the right test for a model artifact, or when a single training run is all you can afford.

## Testing the training procedure

```python
from pytest_stochastic import stochastic_test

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
```

Each call trains from scratch and returns the held-out accuracy. Reading the declaration:

- **`side="greater"`** &mdash; a model that does *better* than claimed is not a bug.
- **`expected=0.90, atol=0.03`** &mdash; a procedure whose expected accuracy is at least 90% passes; one at or below 84% (`expected - 2 * atol`) is caught. Healthy runs of the example network score about 95%: leave this kind of room between what you expect to see and what you claim.
- **`bounds=(0, 1)`** &mdash; all that is known for certain about an accuracy, and checked on every sample.
- **`failure_prob=1e-8`** &mdash; a healthy procedure essentially never fails CI.
- **`miss_prob=1e-2`** &mdash; a broken procedure passes any one run with probability at most 1%.

```
examples/test_training.py::test_training_reaches_accuracy PASSED [sequential, n=44/5081, observed=0.947341]
```

The verdict took 44 training runs. A fixed-sample-size test of the same claim at the same `failure_prob` needs 4,889 (and 10,234 with Hoeffding's inequality). When the procedure is broken, the failure is quick too: with the learning rate set so low that accuracy stalls around 70%, the test fails after about 20 runs.

Because each training run takes far longer than the bookkeeping, the evidence is evaluated after every run: the test never starts a training run it does not need.

### How many runs will it take?

For a passing test the number of runs is governed by `miss_prob` and by the distance between the accuracy you observe and the level you want ruled out. For the example (accuracy about 0.95 with a standard deviation of 0.016 between runs):

| Declaration | `miss_prob` | Training runs |
|---|---|--:|
| `expected=0.90, atol=0.03` | `1e-3` | ~63 |
| `expected=0.90, atol=0.03` | `1e-2` | ~44 |
| `expected=0.90, atol=0.03` | `0.05` | ~30 |
| `expected=0.85, atol=0.05` | `1e-2` | ~23 |
| `expected=0.90, atol=0.03`, `variance=0.05**2` | `1e-2` | ~6 |
| `expected=0.90, atol=0.03`, `variance=0.05**2` | `1e-3` | ~8 |

Why does the first row not stop after five runs, when every one of them scored about 95%? Because `bounds=(0, 1)` alone allows for a procedure that scores 95% most of the time and collapses to chance, or to 0%, on one seed in eight &mdash; and such a procedure does have an expected accuracy below 84%. Five good runs are no evidence against it; about forty are. This is not slack in the method: no valid test can do better with this information[^limit].

[^limit]: To reject "the mean is at most $m$" at level $\beta$ from samples that all equal $x$, any valid test needs at least $\ln(1/\beta)/\ln(x/m)$ samples of a $[0, 1]$-valued variable, since the distribution putting mass $m/x$ on $x$ and the rest on 0 has mean $m$ and produces that data with probability $(m/x)^n$. Here that is 38 runs at $\beta = 10^{-2}$; the test needs about 44.

### Declaring the run-to-run variance

If occasional collapse is not a realistic failure mode for your procedure &mdash; or, better, if you have measured the spread across seeds &mdash; say so:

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

Six training runs. The guarantees now hold *provided the variance bound is true*, so declare a bound with a comfortable margin over what you have observed (here the true standard deviation is about 1.6 points against a declared 5). Unlike `bounds`, a declared variance cannot be checked sample by sample.

### Making each run an independent sample

The guarantees assume that calls are independent draws from one distribution. In practice:

- **Derive all randomness from `rng`.** Seed the framework from it &mdash; `torch.manual_seed(int(rng.integers(2**63)))`, `jax.random.PRNGKey(int(rng.integers(2**32)))` &mdash; so that every call trains with a fresh seed and a failure is reproducible from the reported seed. A training function with a hard-coded seed returns the same value every time, and the test would "certify" that one number.
- **Draw fresh data if the claim is about the data distribution.** If every call trains on the same fixed dataset, the test is about the randomness of initialisation and optimisation *given that dataset*, which is often exactly what you want; just be clear which claim you are making.
- **Return a bounded metric.** Accuracy, AUC, an error rate, or a loss clipped to a known range. An unbounded loss needs a `variance` or `moment_bound` declaration instead.

## Testing a trained model

When the object under test is one model, train it once in a fixture and sample predictions:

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

The fixture is built once; each sample is the 0/1 correctness of one prediction on a freshly drawn example, so 166 samples cost far less than one training run. The claim is about *this* model: the test says nothing about what another seed would have produced.

The same pattern works for any per-example metric with a known range &mdash; a squared error of a probability, a clipped loss, a calibration gap:

```python
    @stochastic_test(expected=0.08, atol=0.02, bounds=(0.0, 1.0), side="less")
    def test_brier_score_on_fresh_examples(self, model, rng):
        x, label = make_moons(1, rng)
        return float((predict_proba(model, x)[0] - label[0]) ** 2)
```

!!! note "Sampling from a finite test set"

    If fresh examples cannot be generated, draw them uniformly *with replacement* from a held-out set: `i = rng.integers(len(test_set))`. The samples are then independent draws whose mean is the model's accuracy on that test set, and the test certifies exactly that quantity.

## When the runs cost too much

Tens of training runs is a real cost. When one run takes a few seconds, 44 of them is a slow test; when one takes hours, it is a test nobody will run. In rough order of preference:

1. **Spend the error budget where it is cheap.** Raise `miss_prob` and widen the tolerance as far as you can accept (see [the table above](#how-many-runs-will-it-take)), and leave `failure_prob` alone.
2. **Declare the run-to-run variance**, if you have measured it, with a margin. This is what takes the example from 44 runs to 6.
3. **Test a trained model instead of the procedure.** One training run and a few hundred cheap predictions certify a claim about that model.
4. **Fix a seed and assert on the result.** This is what is left when even a handful of runs is too many, and it is a reasonable thing to do with your eyes open. It is a regression check on one draw. It tells you the code still produces what it produced before, not that the procedure reaches the accuracy in expectation, and it can start failing on any change that shifts the random stream (a reordered call, a library upgrade), whether or not that change is a bug.

## Checklist

- State the claim one-sided (`side="greater"` for scores, `"less"` for errors).
- Put the threshold where a real regression would cross it, with `atol` leaving room below what healthy runs achieve.
- Keep `failure_prob` small; spend your budget on `miss_prob`.
- Use `bounds` you are certain of. Add `variance` only with a margin you can defend.
- Derive every seed from `rng`.
