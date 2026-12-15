# @stochastic_test

The `@stochastic_test` decorator turns a scalar-returning function into a stochastic test with guaranteed error rates.

## Basic usage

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

The decorator:

1. Validates all parameters at import time (misconfigurations fail immediately)
2. Selects the tightest applicable concentration inequality and from it the worst-case sample size $n_{\max}$
3. At test time, calls your function repeatedly, checks each sample against the declared properties, and updates its evidence
4. Stops as soon as a verdict is certified &mdash; or at $n_{\max}$, where the fixed-sample-size rule decides

## What the test guarantees

Let $\mu$ be the true mean of your function's return value, $\mu_0$ the `expected` value and $\text{tol}$ the tolerance. Whenever the declared distributional properties hold:

| | The claim under test | The test ... | with probability at most |
|---|---|---|---|
| **No flakiness** | holds ($\mu = \mu_0$; or $\mu \ge \mu_0$ for `side="greater"`; or $\mu \le \mu_0$ for `side="less"`) | fails | `failure_prob` |
| **Detection** | is violated by $2\,\text{tol}$ or more | passes | `miss_prob` |

For a violation smaller than $2\,\text{tol}$ neither guarantee applies; the test then passes if the estimated mean is within $\text{tol}$ of `expected` and fails otherwise. Pick the tolerance so that a deviation of $2\,\text{tol}$ is one you definitely want caught, and one much smaller than $\text{tol}$ is one you are content to accept.

[Early stopping](sequential.md) explains how both guarantees are maintained while stopping early.

## Parameters

### Required

#### `expected` (float)

The expected value of the test statistic.

#### Tolerance: `atol` and `rtol`

The effective tolerance is computed as:

$$\text{tol} = \text{atol} + \text{rtol} \times |\text{expected}|$$

At least one of `atol` or `rtol` must be positive. When `expected=0`, you must use `atol` since relative tolerance is meaningless.

```python
# Absolute tolerance of 0.01
@stochastic_test(expected=3.14, atol=0.01, bounds=(0, 10))

# 1% relative tolerance
@stochastic_test(expected=3.14, rtol=0.01, bounds=(0, 10))

# Combined: atol + rtol * |expected| = 0.001 + 0.01 * 3.14 = 0.0324
@stochastic_test(expected=3.14, atol=0.001, rtol=0.01, bounds=(0, 10))
```

### Distributional properties

At least one must be declared. Every guarantee is conditional on the declared properties being true, so declare only what you can justify &mdash; and prefer declarations the framework can check.

#### `bounds` (tuple[float, float])

A tuple `(a, b)` such that every sample lies in $[a, b]$. `expected` must lie within the bounds.

```python
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
```

This is the one property the framework **verifies**: a sample outside the bounds (beyond floating-point noise) fails the test with a [`PropertyViolationError`](../api.md). Bounds are also the most efficient declaration to stop early on: the evidence process for bounded data adapts automatically to the variance it observes, so a statistic that varies little settles quickly even when its range is wide.

The worst-case sample size uses where `expected` sits within the bounds: a mean near either end of the range implies a small variance, so an accuracy near 0.95 needs under half the worst case of a mean of 0.5.

#### `variance` (float)

An upper bound on $\text{Var}(X_i)$. Usable on its own &mdash; no bounds or tail assumptions needed, so it covers heavy-tailed statistics &mdash; and combined with `bounds` it tightens the worst case further.

```python
@stochastic_test(expected=0.5, atol=0.05, variance=1/12)
```

#### `sub_gaussian_param` (float)

The sub-Gaussian parameter $\sigma$ such that $\mathbb{E}[e^{\lambda(X - \mu)}] \leq e^{\lambda^2 \sigma^2 / 2}$ for all $\lambda$. A Gaussian is sub-Gaussian with its standard deviation; a variable bounded in $[a, b]$ with $(b-a)/2$.

```python
@stochastic_test(expected=0.0, atol=0.1, sub_gaussian_param=1.0)
```

#### `moment_bound` (tuple[float, float])

A tuple `(p, M)` with $p > 1$ such that $\mathbb{E}[|X - \mu|^p] \leq M$. With $1 < p < 2$ this covers distributions with infinite variance; with $p \ge 2$ it is used through the variance bound $M^{2/p}$ it implies.

```python
@stochastic_test(expected=0.0, atol=0.1, moment_bound=(2, 1.0))
```

#### `symmetric` (bool)

Set to `True` if the distribution is symmetric about its mean. Requires `bounds` with `expected` strictly inside them. A symmetric distribution with mean $\mu$ supported in $[a, b]$ actually concentrates within $\mu \pm \min(b-\mu, \mu-a)$, which lowers the worst-case sample size whenever `expected` is off-center in the bounds (two-sided tests only).

```python
@stochastic_test(
    expected=0.3, atol=0.05, bounds=(0, 1), symmetric=True
)
```

### Test configuration

#### `failure_prob` (float, default: 1e-8)

Bound on the probability of a **false failure** (a correct implementation failing the test). It is the flakiness of the test.

A stricter `failure_prob` raises the worst-case sample size $n_{\max}$ and the evidence required to *fail* a test, but hardly affects how many samples a *passing* test uses &mdash; so there is little reason to relax it.

```python
# Fails falsely less than once in 10 billion runs; a passing run is no slower
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), failure_prob=1e-10)
```

#### `miss_prob` (float, default: `max(failure_prob, 1e-3)`)

Bound on the probability of a **false pass** (the test passing although the mean is off by $2\,\text{tol}$ or more). It is the parameter that determines how many samples a passing test uses.

```python
# Expensive samples: accept a 5% chance of missing a regression on any one run
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), miss_prob=0.05)

# Release gate: a broken build must essentially never pass
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), miss_prob=1e-8)
```

The default is deliberately looser than `failure_prob`. A false failure costs someone an investigation on every occurrence across every run of a healthy suite; a false pass only matters when the code is actually broken, and a broken build is tested again on every later run. A regression that slips through one run with probability $10^{-3}$ slips through two with probability $10^{-6}$.

#### `side` (str, default: "two-sided")

Which claim is tested:

- `"two-sided"` &mdash; $\mu = \mu_0$. Passes when $|\hat{\mu} - \mu_0| < \text{tol}$.
- `"greater"` &mdash; $\mu \ge \mu_0$. Passes when $\hat{\mu} > \mu_0 - \text{tol}$; fails only if the mean is too *low*.
- `"less"` &mdash; $\mu \le \mu_0$. Passes when $\hat{\mu} < \mu_0 + \text{tol}$; fails only if the mean is too *high*.

One-sided tests are the natural form for quality thresholds ("accuracy is at least 0.9", "error is at most 0.05") and need fewer samples, since only one direction has to be ruled out.

```python
@stochastic_test(
    expected=0.9, atol=0.03, bounds=(0, 1), side="greater"
)
```

#### `seed` (int | None, default: None)

Fix the RNG seed for deterministic reproducibility. When `None`, a random seed is generated and reported on failure for debugging.

```python
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), seed=42)
```

#### `sequential` (bool, default: True)

Set to `False` to disable early stopping: the test then always draws the full fixed sample size and applies the classical rule. Use it when you need the sample count to be identical on every run, or to compare against the fixed-sample-size behaviour.

```python
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), sequential=False)
```

## Test function signature

Your test function is called once per sample and must return one **finite numeric scalar**: a Python or NumPy number, or a zero-dimensional array or tensor (`np.asarray(0.3)`, a 0-d PyTorch or JAX tensor). Booleans, arrays with more than one element, `NaN` and infinities are rejected with an error that names the offending call.

Each call must be an independent draw from the same distribution; the guarantees are statements about the mean of that distribution.

### Randomness

If the function has an `rng` parameter, it receives a seeded `numpy.random.Generator` (see [RNG & reproducibility](rng.md)):

```python
@stochastic_test(expected=3.5, atol=0.2, bounds=(1, 6))
def test_die(rng):
    return rng.integers(1, 7)
```

### Fixtures, parametrization and classes

Every parameter other than `rng` is an ordinary pytest argument. Fixtures are resolved once per test and the same objects are passed to every call:

```python
import pytest

@pytest.fixture
def dataset():
    return load_dataset()            # built once per test

@pytest.mark.parametrize("batch_size", [16, 64])
@stochastic_test(expected=1.0, rtol=0.05, variance=0.25)
def test_gradient_estimator_is_unbiased(dataset, batch_size, rng):
    batch = dataset.sample(batch_size, rng)
    return estimate(batch) / exact(dataset)

class TestSampler:
    scale = 2.0

    @stochastic_test(expected=1.0, atol=0.1, bounds=(0, 2))
    def test_mean(self, rng):
        return self.scale * rng.uniform(0, 1)
```

Because fixtures are shared between the calls, a fixture that is itself random (a model trained in the fixture, say) is held *fixed* for the test: the claim tested is then about that particular object. To test the randomness of the construction itself, do the construction inside the test function. [Testing ML training](ml-training.md) discusses the difference.

## How samples are spent

Two things determine the cost of a test:

- **The worst case, $n_{\max}$.** The framework evaluates every [concentration bound](../bounds.md) applicable to the declared properties and takes the one needing the fewest samples. A test never draws more than this.
- **The evidence.** After each sample the framework updates anytime-valid evidence against "the claim holds" and against "the claim is violated by $2\,\text{tol}$". The test stops when one of them is refuted at the required level. How soon depends on the data: a statistic with little noise, or a mean far from the boundary being ruled out, stops early.

Samples are examined in small batches sized so that the bookkeeping stays negligible next to cheap test functions, while a function that takes longer than a fraction of a millisecond is examined after every single call &mdash; an expensive sample is never followed by an unnecessary one. Batching does not affect the verdict or the reported sample count.

## Verbose output

With `pytest -v`, stochastic tests report how they were decided:

```
test_example.py::test_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

`n=157/3702` means the verdict was certified after 157 samples out of a worst case of 3,702. A test that reaches the worst case (or runs with `sequential=False`) reports the concentration bound that decided it:

```
test_example.py::test_mean PASSED [bentkus, n=3581, observed=0.498212]
```

On failure, the seed is reported for reproduction:

```
FAILED [sequential, n=59/3702, seed=12345]: observed mean 0.652 is incompatible
  with mean == 0.5 at failure_prob=1e-08 (expected=0.5, tol=0.05)
```
