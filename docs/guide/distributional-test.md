# @distributional_test

`@stochastic_test` checks a mean. `@distributional_test` checks that a function's outputs follow a whole reference distribution, using a standard goodness-of-fit test.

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

The decorator draws `n_samples` values from your function, runs the chosen test against the reference distribution, and passes if the p-value exceeds `significance`. Parameters are validated at import time.

It is a simpler tool than `@stochastic_test`. There are no declared properties, no bound selection and no early stopping. You choose the sample size yourself.

## Parameters

### `reference`

The distribution you claim your function follows: a frozen SciPy continuous distribution, which provides `.cdf` (and `.rvs` and `.ppf`, which some tests need).

```python
from scipy import stats

reference=stats.norm(0, 1)         # standard normal
reference=stats.expon(scale=0.5)   # exponential with rate 2
reference=stats.beta(2, 5)         # Beta(2, 5)
```

### `test` (default: "ks")

| Test | | Use it |
|------|---|---|
| `"ks"` | Kolmogorov-Smirnov | by default; it works well for most continuous distributions |
| `"anderson"` | Anderson-Darling (k-sample) | when the tails matter, since it weights them more than KS does |
| `"chi2"` | Chi-squared goodness-of-fit | for discrete-like distributions, or when the CDF is expensive to evaluate pointwise |

The KS test is `scipy.stats.kstest(samples, reference.cdf)`, which compares the empirical CDF to the reference CDF.

The chi-squared test bins the samples by quantiles of the reference distribution ($\sqrt{n}$ bins, at least 10) and compares observed with expected counts.

The Anderson test uses `scipy.stats.anderson_ksamp` to compare your samples with an equal-sized sample drawn from the reference distribution.

### `significance` (default: 1e-6)

The significance level $\alpha$. The test passes when the p-value exceeds it, so a smaller value makes a false failure less likely, as `failure_prob` does for `@stochastic_test`.

!!! warning "`test=\"anderson\"` requires `0.001 <= significance < 0.25`"

    SciPy's `anderson_ksamp` only reports p-values within $[0.001, 0.25]$.
    Below that floor the test could never fail, so the decorator rejects
    such configurations with a `ConfigurationError` at import time. Use
    `test="ks"`, which has exact p-values, when you need a smaller
    significance level.

### `n_samples` (default: 10_000)

How many samples to draw. More samples give the test more power to detect a difference, and take longer.

### `seed` (default: None)

Fixes the RNG seed. With `None`, a random seed is generated and reported on failure.

## The test function

As with `@stochastic_test`, the function returns one numeric scalar per call and may take an `rng` parameter:

```python
@distributional_test(reference=stats.norm(0, 1))
def test_normal(rng):
    return rng.standard_normal()
```

## Output

With `pytest -v`, the test reports its statistic and p-value:

```
test_dist.py::test_normal PASSED [ks, n=10000, stat=0.00812, p=0.523, sig=1e-06]
```

On failure:

```
Distributional test FAILED [ks, n=10000, stat=0.142, p=2.3e-08, sig=1e-06] (seed=12345)
```
