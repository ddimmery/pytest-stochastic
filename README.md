# pytest-stochastic

[![CI](https://github.com/ddimmery/pytest-stochastic/actions/workflows/ci.yml/badge.svg)](https://github.com/ddimmery/pytest-stochastic/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/pytest-stochastic.svg)](https://pypi.org/project/pytest-stochastic/)
[![Python versions](https://img.shields.io/pypi/pyversions/pytest-stochastic.svg)](https://pypi.org/project/pytest-stochastic/)
[![License](https://img.shields.io/pypi/l/pytest-stochastic.svg)](https://github.com/ddimmery/pytest-stochastic/blob/main/LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/badge/type--checked-ty-blue)](https://github.com/astral-sh/ty)
[![pytest](https://img.shields.io/badge/pytest-plugin-orange)](https://docs.pytest.org/)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-blue)](https://ddimmery.github.io/pytest-stochastic/)

**Principled stochastic unit testing for pytest.**

pytest-stochastic replaces arbitrary sample counts and thresholds in stochastic
tests with statistical guarantees. Declare what you know about your test statistic
and how much flakiness you can tolerate; the framework decides how many samples to
draw, **stops as soon as the evidence is conclusive**, and guarantees both that a
correct implementation (almost) never fails and that a broken one (almost) never
passes.

## Why pytest-stochastic?

Stochastic tests are notoriously flaky. Common approaches either:

- Use **too few samples**, leading to false failures
- Use **far too many samples** "just to be safe," wasting CI time
- Pick thresholds by **trial and error** with no statistical justification

pytest-stochastic lets you state the two error rates you care about instead:

- `failure_prob` — how often a *correct* implementation may fail the test
  (default 10⁻⁸: effectively never flaky), and
- `miss_prob` — how often a *broken* implementation may pass it (default 10⁻³),

and then spends exactly as many samples as the data in front of it require.

## Features

- **`@stochastic_test`** — Test that a statistic's mean matches an expected value
  within tolerance, with guaranteed false-failure *and* false-pass rates
- **Early stopping** — Evidence is tracked with anytime-valid test martingales, so a
  test stops the moment its verdict is certain: from about **7× fewer samples** than
  a classical fixed-sample-size test when the data are as noisy as the declared
  properties allow, to **100× fewer or more** for low-noise statistics
- **Built for expensive samples** — When one sample is a simulation or a
  neural-network training run, a clear pass or fail takes a handful of runs, never
  one more than needed
- **Automatic bound selection** — The worst-case sample count comes from the
  tightest of nine concentration bounds (Hoeffding, Chernoff-KL, Bentkus, Bernstein,
  tuned Bernstein, symmetric, sub-Gaussian, median-of-means, Catoni) for the
  properties you declare
- **Plain pytest** — Fixtures, parametrization and test classes work as usual
- **Checked assumptions** — Samples outside the declared `bounds`, or `NaN`/`inf`,
  fail the test instead of silently voiding the guarantee
- **`@distributional_test`** — Test that outputs follow a reference distribution
  using KS, chi-squared, or Anderson-Darling tests
- **Tune mode** — `pytest --stochastic-tune` profiles tests and persists a rigorous
  variance bound to `.stochastic.toml`, lowering the worst-case sample count
- **RNG injection** — Reproducible tests via automatic seed management and optional
  `rng` parameter injection

## Installation

```bash
pip install pytest-stochastic
```

The plugin registers automatically with pytest via the `pytest11` entry point — no
additional configuration is needed.

### Requirements

- Python 3.11+
- pytest 7.0+
- NumPy 1.24+
- SciPy 1.10+

## Quick Start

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

```
$ pytest test_example.py -v
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

The test function was called 157 times. After each call the framework updated its
evidence, and at the 157th it could certify — with error probability at most
10⁻³ — that the mean is neither below 0.4 nor above 0.6, so it stopped. Had the
evidence stayed inconclusive it would have continued up to the worst-case 3,702
samples, where a classical fixed-sample-size bound decides. A fixed-sample-size
test of the same claim needs 3,823 samples (Hoeffding) every time.

What the test guarantees, given that every sample really lies in `[0, 1]`:

- if the mean is 0.5, it fails with probability at most `failure_prob` = 10⁻⁸;
- if the mean is off by `2 * atol` = 0.1 or more, it passes with probability at
  most `miss_prob` = 10⁻³.

## How Many Samples?

A passing test needs enough evidence to rule out a mean that is off by `2 * tol`;
how much that takes depends on `miss_prob`, on the tolerance, and on how noisy the
samples actually are — not on `failure_prob`, which you can keep tiny for free.
Typical sample counts for the test above:

| Setting | Samples used |
|---|--:|
| Fixed sample size, Hoeffding | 3,823 |
| Early stopping, `miss_prob=1e-8` | ~430 |
| Early stopping, default `miss_prob=1e-3` | ~190 |
| Early stopping, `miss_prob=0.05` | ~100 |

Low-noise statistics stop much sooner. On the documentation's
[worked example](https://ddimmery.github.io/pytest-stochastic/guide/example/)
(an OLS slope with a wide range but small variance), declaring only the bounds:

| | Samples |
|---|--:|
| Fixed sample size, Hoeffding | 75,886 |
| Early stopping | ~180 |

Declaring more (`variance`, `sub_gaussian_param`, `moment_bound`) reduces both the
typical and the worst-case count further. `benchmarks/sample_counts.py` reproduces
these numbers for a dozen typical tests; with *both* error rates held at 10⁻⁸ the
reduction ranges from about 3× to over 100×.

## Testing a Training Procedure

When each sample is a training run, sample count is everything:

```python
@stochastic_test(
    expected=0.90,        # claim: expected held-out accuracy is at least 90% ...
    atol=0.03,            # ... and a procedure at or below 84% must be caught
    bounds=(0, 1),
    side="greater",
    failure_prob=1e-8,    # a healthy procedure essentially never fails CI
    miss_prob=1e-2,       # a broken one slips through at most 1% of the time
)
def test_training_reaches_accuracy(rng):
    model = train(seed=int(rng.integers(2**32)))
    return evaluate(model)   # accuracy on held-out data, in [0, 1]
```

For a procedure that reaches about 95% accuracy this stops after roughly 45
training runs (a fixed-sample-size Hoeffding test: 10,234), and after about 6 if you
can also declare a bound on the run-to-run variance. A procedure that has
regressed to 70% is failed after about 20 runs. See the
[ML training guide](https://ddimmery.github.io/pytest-stochastic/guide/ml-training/)
for the patterns, including testing a single trained model with cheap per-example
samples.

## Distributional Tests

Test that outputs follow a specific distribution:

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

Supported tests: Kolmogorov-Smirnov (`"ks"`), chi-squared (`"chi2"`), and
Anderson-Darling (`"anderson"`).

## Tune Mode

Automatically discover a variance bound without manual calculation:

```bash
# Profile tests and save results to .stochastic.toml
pytest --stochastic-tune

# Subsequent runs automatically use tuned variance
pytest
```

Tune mode collects 50,000 samples per test (configurable via
`--stochastic-tune-samples`), computes a distribution-free upper confidence bound
on the variance of each test that declares `bounds` (every parametrization is
profiled separately), and persists the results. On subsequent runs the tuned
variance lowers the worst-case sample count. (With early stopping, the *typical* sample count of a
bounded test already adapts to the variance on its own, so tune mode matters
mostly for the worst case and for `sequential=False`.)

## Documentation

Full documentation is available at
[ddimmery.github.io/pytest-stochastic](https://ddimmery.github.io/pytest-stochastic/),
including:

- [Getting Started](https://ddimmery.github.io/pytest-stochastic/getting-started/) — Installation and your first test
- [User Guide](https://ddimmery.github.io/pytest-stochastic/guide/stochastic-test/) — Detailed decorator usage
- [Early Stopping](https://ddimmery.github.io/pytest-stochastic/guide/sequential/) — The guarantees and how samples are saved
- [Testing ML Training](https://ddimmery.github.io/pytest-stochastic/guide/ml-training/) — Tests whose samples are training runs
- [Concentration Bounds](https://ddimmery.github.io/pytest-stochastic/bounds/) — The mathematics behind sample size selection
- [Tune Mode](https://ddimmery.github.io/pytest-stochastic/guide/tune-mode/) — Empirical profiling for tighter bounds
- [API Reference](https://ddimmery.github.io/pytest-stochastic/api/) — Complete API documentation

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
