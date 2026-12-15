# Getting started

## Installation

Install pytest-stochastic with pip:

```bash
pip install pytest-stochastic
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add pytest-stochastic
```

The plugin registers automatically with pytest via the `pytest11` entry point. No additional configuration is needed.

### Requirements

- Python 3.11+
- pytest 7.0+
- NumPy 1.24+
- SciPy 1.10+

## Your first stochastic test

Create a test file `test_example.py`:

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

Run it:

```bash
pytest test_example.py -v
```

```
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

### What happened

1. The `@stochastic_test` decorator validated your parameters at import time
2. It computed the worst-case sample size ($n_{\max} = 3{,}702$) from the tightest concentration bound applicable to a variable bounded in $[0, 1]$
3. It called `test_uniform_mean` repeatedly, injecting a seeded RNG, and updated its statistical evidence after every call
4. After 157 calls the evidence certified that the mean is neither below 0.4 nor above 0.6, and the running mean was within 0.05 of the expected value 0.5 &mdash; so the test passed without drawing the remaining 3,545 samples

The report reads `n=<samples used>/<worst case>`. How early a test stops depends on the data: the clearer the verdict, the fewer samples it takes.

### What the test guarantees

Write $\text{tol}$ for the tolerance (here 0.05). Provided the declared properties hold (every sample really lies in $[0, 1]$):

- **A correct implementation does not fail.** If the mean equals `expected`, the test fails with probability at most `failure_prob` (default $10^{-8}$).
- **A broken implementation does not pass.** If the mean is off by $2\,\text{tol}$ or more, the test passes with probability at most `miss_prob` (default $10^{-3}$).

In between &mdash; a mean that is off, but by less than $2\,\text{tol}$ &mdash; either verdict is possible; the test passes when the estimate lands within $\text{tol}$ of `expected`. Choose the tolerance so that a deviation of $2\,\text{tol}$ is one you definitely want caught. See [Early stopping](guide/sequential.md) for the details.

## Understanding the parameters

### `expected`

The true expected value of the test statistic. Your test function should return values whose mean equals this.

### `atol` and `rtol`

Tolerance specification. The effective tolerance is:

$$\text{tol} = \text{atol} + \text{rtol} \times |\text{expected}|$$

At least one must be positive. Use `atol` for absolute tolerance and `rtol` for relative tolerance.

### `bounds`

A tuple `(a, b)` guaranteeing each sample lies in $[a, b]$. The framework checks every sample against it and fails the test with a `PropertyViolationError` if one falls outside, because all guarantees rest on the declaration.

### `failure_prob`

The largest acceptable probability of a false failure. Default is $10^{-8}$, meaning a correct implementation fails less than once in 100 million runs. Making it smaller is cheap: it raises the worst-case sample count slightly and leaves the samples used by a passing test essentially unchanged.

### `miss_prob`

The largest acceptable probability of a false pass. Default is $10^{-3}$ (or `failure_prob`, if that is larger). This is the parameter that governs how many samples a passing test uses: a larger `miss_prob` stops earlier.

## Say what you know

You never choose a concentration inequality yourself. You state what you can justify about your test statistic, and the framework uses the tightest bound those statements support. The more you can state, the fewer samples the test can need:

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

With the variance declared, the worst-case sample count drops from 3,702 to 1,361. (The number of samples a typical run uses changes little here: with `bounds` declared, early stopping already adapts to the variance it observes.) Without `bounds`, a declared `variance`, `sub_gaussian_param` or `moment_bound` is what makes the test possible at all.

If you have no variance to declare, that is the normal case, and nobody should derive one by hand for a unit test. A test with `bounds` works without it, and [tune mode](guide/tune-mode.md) will measure a rigorous bound for you.

## Tests that use fixtures

A stochastic test is an ordinary pytest test: it can request fixtures, be parametrized, and live in a class. Everything except `rng` is resolved by pytest once and passed to every call:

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

## Distributional tests

To test that outputs follow a specific distribution:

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

See the [@distributional_test guide](guide/distributional-test.md) for details.

## Next steps

- [@stochastic_test guide](guide/stochastic-test.md) &mdash; All decorator parameters and usage patterns
- [Early stopping](guide/sequential.md) &mdash; The guarantees, and what determines how many samples a test uses
- [Testing ML training](guide/ml-training.md) &mdash; Tests whose samples are training runs
- [Concentration bounds reference](bounds.md) &mdash; How worst-case sample sizes are computed
- [Tune mode](guide/tune-mode.md) &mdash; Automatically discover variance for tighter bounds
