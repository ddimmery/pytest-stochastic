# Getting started

## Installation

```bash
pip install pytest-stochastic
```

Or `uv add pytest-stochastic`, with [uv](https://docs.astral.sh/uv/). You need Python 3.11+, pytest 7.0+, NumPy 1.24+ and SciPy 1.10+. The plugin registers itself with pytest, so there's nothing to configure.

## Your first stochastic test

Put this in `test_example.py`:

```python
from pytest_stochastic import stochastic_test

@stochastic_test(
    expected=0.5,
    atol=0.05,
    bounds=(0, 1),
)
def test_uniform_mean(rng):
    return rng.uniform(0, 1)
```

and run it:

```bash
pytest test_example.py -v
```

```
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

The decorator called `test_uniform_mean` over and over, handing it a seeded random generator, and treated each return value as one sample. After 157 samples it was sure enough of the mean to pass the test. The second number, 3,702, is the most it would ever have drawn: the worst-case sample size from the tightest concentration bound for a variable in $[0, 1]$.

How early a test stops depends on the data. The clearer the answer, the fewer samples it takes.

## What the test guarantees

Call the tolerance $\text{tol}$ (0.05 here). As long as every sample really lies in $[0, 1]$:

- If the mean equals `expected`, the test fails with probability at most `failure_prob`, which defaults to $10^{-8}$. A correct implementation doesn't flake.
- If the mean is off by $2\,\text{tol}$ or more, the test passes with probability at most `miss_prob`, which defaults to $10^{-3}$. A broken implementation gets caught.

A mean that is off by less than $2\,\text{tol}$ can go either way. The test passes when its estimate lands within $\text{tol}$ of `expected`. So choose the tolerance such that an error of $2\,\text{tol}$ is one you definitely want caught. [Early stopping](guide/sequential.md) has the details.

## The parameters

These are the ones in the example. The [@stochastic_test guide](guide/stochastic-test.md) covers the rest.

- `expected` is the value the mean of the samples should have.
- `atol` and `rtol` set the tolerance, $\text{tol} = \text{atol} + \text{rtol} \times |\text{expected}|$. At least one must be positive.
- `bounds` is a range `(a, b)` that every sample lies in. It is checked: a sample outside it fails the test with a `PropertyViolationError`, because every guarantee rests on the declaration being true.
- `failure_prob` is how often a correct implementation may fail. Making it smaller is nearly free. It raises the worst case a little and leaves the samples a passing test uses about the same.
- `miss_prob` is how often a broken implementation may pass. This is the one that decides how many samples a passing test uses, so raise it to stop sooner. It defaults to $10^{-3}$, or to `failure_prob` if that is larger.

## Say what you know

You never choose a concentration inequality. You declare what you can justify about the statistic, and the plugin uses the tightest bound that applies:

```python
@stochastic_test(
    expected=0.5,
    atol=0.05,
    bounds=(0, 1),
    variance=1/12,          # Var(Uniform(0,1)) = 1/12
)
def test_uniform_mean_tight(rng):
    return rng.uniform(0, 1)
```

Declaring the variance drops the worst case from 3,702 samples to 1,361. A typical run changes little here, because a test with `bounds` already adapts to the variance it sees. Without `bounds`, it's a declared `variance`, `sub_gaussian_param` or `moment_bound` that makes the test possible at all.

Not knowing the variance is the normal case, and deriving one for a unit test is overkill. `bounds` alone will do, and [tune mode](guide/tune-mode.md) can measure a rigorous variance bound for you.

## Fixtures

A stochastic test is an ordinary pytest test. It can request fixtures, be parametrized and live in a class. Everything except `rng` is resolved once by pytest and passed to every call:

```python
import pytest

@pytest.fixture(scope="module")
def model():
    return train_model()          # runs once

@stochastic_test(expected=0.9, atol=0.03, bounds=(0, 1), side="greater")
def test_model_accuracy(model, rng):
    x, y = draw_example(rng)      # runs once per sample
    return float(model.predict(x) == y)
```

## Testing a whole distribution

`@stochastic_test` is about a mean. To check that outputs follow a particular distribution, use [`@distributional_test`](guide/distributional-test.md):

```python
from pytest_stochastic import distributional_test
from scipy import stats

@distributional_test(
    reference=stats.norm(0, 1),
    test="ks",
    significance=1e-6,
    n_samples=10_000,
)
def test_standard_normal(rng):
    return rng.standard_normal()
```
