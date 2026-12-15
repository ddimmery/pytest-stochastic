# pytest-stochastic

**Principled stochastic unit testing for pytest.**

pytest-stochastic replaces arbitrary sample counts and thresholds in stochastic tests with statistical guarantees. You declare what you know about your test statistic and how much flakiness you can tolerate; the framework decides how many samples to draw, **stops as soon as the evidence is conclusive**, and guarantees both that a correct implementation (almost) never fails and that a broken one (almost) never passes.

## Why pytest-stochastic?

Stochastic tests are notoriously flaky. Common approaches either:

- Use too few samples, leading to false failures
- Use far too many samples "just to be safe," wasting CI time
- Pick thresholds by trial and error with no statistical justification

pytest-stochastic lets you state the two error rates you care about instead &mdash; how often a *correct* implementation may fail (`failure_prob`, default $10^{-8}$) and how often a *broken* one may pass (`miss_prob`, default $10^{-3}$) &mdash; and then spends exactly as many samples as the data in front of it require.

## Key Features

- **`@stochastic_test`** &mdash; Test that a statistic's mean matches an expected value within tolerance, with guaranteed false-failure *and* false-pass rates
- **Early stopping** &mdash; Evidence is tracked with anytime-valid test martingales, so a test stops the moment its verdict is certain: from about 7&times; fewer samples than a classical fixed-sample-size test when the data are as noisy as the declared properties allow, to 100&times; fewer or more for low-noise statistics
- **Built for expensive samples** &mdash; When one sample is a simulation or a [neural-network training run](guide/ml-training.md), a clear pass or fail takes a handful of runs, never one more than needed
- **Automatic bound selection** &mdash; The worst-case sample count comes from the tightest of nine concentration bounds for the properties you declare
- **Plain pytest** &mdash; Fixtures, parametrization and test classes work as usual
- **Checked assumptions** &mdash; Samples outside the declared `bounds`, or `NaN`/`inf`, fail the test instead of silently voiding the guarantee
- **`@distributional_test`** &mdash; Test that outputs follow a reference distribution using KS, chi-squared, or Anderson-Darling tests
- **Tune mode** &mdash; Run `--stochastic-tune` to profile tests and persist a rigorous variance bound to `.stochastic.toml`
- **RNG injection** &mdash; Reproducible tests via automatic seed management and optional `rng` parameter injection

## Quick Example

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

```
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

The test stopped after 157 calls, once it could certify that the mean is neither below 0.4 nor above 0.6. A fixed-sample-size test of the same claim draws 3,823 samples every time. If the mean is 0.5 the test fails with probability at most $10^{-8}$; if the mean is off by 0.1 or more it passes with probability at most $10^{-3}$.

## Installation

```bash
pip install pytest-stochastic
```

## Next Steps

- [Getting Started](getting-started.md) &mdash; Installation and your first test
- [User Guide](guide/stochastic-test.md) &mdash; Detailed decorator usage
- [Early Stopping](guide/sequential.md) &mdash; The guarantees and how samples are saved
- [Testing ML Training](guide/ml-training.md) &mdash; Tests whose samples are training runs
- [Concentration Bounds](bounds.md) &mdash; The mathematics behind worst-case sample sizes
- [Tune Mode](guide/tune-mode.md) &mdash; Empirical profiling for tighter bounds
