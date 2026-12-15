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

Sooner or later most software has some randomness in it, and tests of random
functions are frustrating to write. You draw 1,000 samples (a nice round number),
assert that their mean is the right value to within a tolerance picked by feel,
watch the test pass, and move on. Three months later it fails on an unrelated
change and nobody can say why.

The usual responses are to

- crank up the sample count until the failures stop,
- widen the tolerance until the test is effectively vacuous, or
- mark the test as flaky, or hard-code a seed that happens to pass, and move on.

These are symptoms of one problem: there is no principled connection between the
statistical properties of the test and the sample count and tolerance chosen for
it. The cost is easy to miss, because the failure is silent. A test with a
too-wide tolerance or a too-small sample count happily passes code that is subtly
wrong, and you feel confident anyway, because a test exists that supposedly
verifies the behaviour. This matters more when an AI assistant writes the code:
the loop of writing, running the tests and fixing what they catch only converges
on working software if the tests can tell right from wrong.

## The idea

pytest-stochastic makes the connection between a test and its statistical
guarantee explicit. You declare what you know about your test statistic (its
bounds, its variance, a sub-Gaussian parameter, whatever you've got) and how
often you can live with the test being wrong. The framework does the rest: it
works out how many samples that could take, draws them, and stops as soon as the
evidence is conclusive.

```python
from pytest_stochastic import stochastic_test

@stochastic_test(
    expected=0.5,
    atol=0.05,
    bounds=(0, 1),
    failure_prob=1e-8,
)
def test_uniform_mean(rng):
    return rng.uniform(0, 1)
```

```
$ pytest test_example.py -v
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

That `failure_prob=1e-8` is a guarantee, given the invariants you declared: so
long as every sample really does lie in `[0, 1]`, a correct implementation fails
this test less than once in 100 million runs. (It is also the default.)

There is a second guarantee, and it is the one a hand-rolled test never has. A
broken implementation, one whose mean is off by `2 * atol` = 0.1 or more, passes
with probability at most `miss_prob`, which defaults to 10⁻³. The tolerance is
still yours to choose, but it now says exactly which errors the test is
guaranteed to catch.

The test function was called 157 times. After each call the framework updated its
evidence, and at the 157th it could certify that the mean is neither below 0.4
nor above 0.6, so it stopped. Had the evidence stayed inconclusive it would have
continued up to the worst case of 3,702 samples, where the tightest applicable
[concentration inequality](https://en.wikipedia.org/wiki/Concentration_inequality)
in a registry of nine decides. A classical fixed-sample-size test of the same
claim, sized with
[Hoeffding's inequality](https://en.wikipedia.org/wiki/Hoeffding%27s_inequality),
draws 3,823 samples every time.

## Say what you know

You do not have to work out which concentration inequality fits your test. You
state the assumptions you can justify, and the framework uses the tightest bound
they support (Hoeffding, Chernoff-KL, Bentkus, Bernstein, tuned Bernstein,
symmetric, sub-Gaussian, median-of-means or Catoni).

If you only know the range of your statistic, the worst case is sized for the
largest variance that range allows. Declare the variance and bounds that use it
take over, often much tighter. Know the
[sub-Gaussian](https://en.wikipedia.org/wiki/Sub-Gaussian_distribution) parameter
and you can do better still. The documentation's
[worked example](https://ddimmery.github.io/pytest-stochastic/guide/example/)
tests an OLS slope estimator three ways:

| Declared | Classical fixed sample size | Worst case | Typical run |
|---|--:|--:|--:|
| `bounds` | 75,886 | 73,076 | ~180 |
| `bounds` + `variance` | 1,245 | 153 | ~23 |
| `sub_gaussian_param` | 113 | 117 | ~16 |

All three rows carry the same probabilistic guarantee. The classical column falls
by nearly three orders of magnitude as more is declared. The last column shows
what early stopping adds: even with nothing but bounds, the evidence adapts to
the spread the samples actually have, so the test rarely goes anywhere near its
worst case.

How many samples a passing test uses depends on `miss_prob`, on the tolerance,
and on how noisy the samples actually are. It does not depend on `failure_prob`,
which you can keep tiny for free. Typical counts for the uniform test above:

| Setting | Samples used |
|---|--:|
| Fixed sample size, Hoeffding | 3,823 |
| Early stopping, `miss_prob=1e-8` | ~430 |
| Early stopping, default `miss_prob=1e-3` | ~190 |
| Early stopping, `miss_prob=0.05` | ~100 |

`benchmarks/sample_counts.py` reproduces these numbers for a dozen typical tests.
Against a classical fixed sample size the reduction runs from about 7× when the
data are as noisy as the declared properties allow to 100× or more for low-noise
statistics; with *both* error rates held at 10⁻⁸ it runs from about 3× to over
100×.

## But I don't know my variance

Nor should you have to. Deriving a variance analytically for the sake of a unit
test is overkill.

Most of the time `bounds` are enough: a bounded test learns the spread of its
samples as it runs, which is why the first row of the OLS table stops after about
180 samples rather than 73,076.

For the worst case there is tune mode:

```bash
# Profile tests and save results to .stochastic.toml
pytest --stochastic-tune

# Subsequent runs automatically use the tuned variance
pytest
```

Tune mode collects 50,000 samples per test (configurable via
`--stochastic-tune-samples`), computes a distribution-free upper confidence bound
on the variance of each test that declares `bounds` (every parametrization is
profiled separately), and writes the results to `.stochastic.toml`. Commit that
file and subsequent runs use it automatically: the worst case of the uniform test
above drops from 3,702 samples to about 1,600.

## Testing a training procedure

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
training runs (a fixed-sample-size Hoeffding test: 10,234), and after about 6 if
you can also declare a bound on the run-to-run variance. A procedure that has
regressed to 70% is failed after about 20 runs. Whether 45 runs is affordable
depends on what one run costs; the
[ML training guide](https://ddimmery.github.io/pytest-stochastic/guide/ml-training/)
covers the cheaper patterns, including testing a single trained model with
per-example samples.

## What else

A `@distributional_test` decorator for goodness-of-fit testing against a
reference distribution, with Kolmogorov-Smirnov (`"ks"`), chi-squared (`"chi2"`)
and Anderson-Darling (`"anderson"`) tests:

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

Also:

- RNG injection, with the seed reported on failure so that a failing run can be
  reproduced.
- Plain pytest. Fixtures, parametrization and test classes work as usual.
- Checked assumptions. A sample outside the declared `bounds`, or a `NaN`, fails
  the test instead of silently voiding the guarantee.
- Sensible error messages when you misconfigure things, raised at import time
  rather than halfway through a run.

## Why bother

Ad-hoc thresholds and magic sample counts are technical debt that compounds
quietly. This is an attempt to do better, and it helps most when individual
evaluations are cheap: you get faster, more reliable tests, or at least a clear
view of the trade-off between the two. When each evaluation is expensive, tens of
them can still be more than a test suite can afford, and the documentation says
so where it applies.

None of this is new mathematics. Concentration inequalities and test martingales
are standard tools; the plugin packages them so that a test can state its
assumptions and get its guarantee. The longer story of why it exists is in the
writeup,
[Better testing through concentration](https://ddimmery.com/posts/pytest-stochastic/)
(written before early stopping was added, so its sample counts differ from the
ones here).

## Installation

```bash
pip install pytest-stochastic
```

The plugin registers automatically with pytest via the `pytest11` entry point; no
additional configuration is needed.

Requirements: Python 3.11+, pytest 7.0+, NumPy 1.24+, SciPy 1.10+.

## Documentation

Full documentation is at
[ddimmery.github.io/pytest-stochastic](https://ddimmery.github.io/pytest-stochastic/),
including:

- [Getting started](https://ddimmery.github.io/pytest-stochastic/getting-started/): installation and your first test
- [Worked example](https://ddimmery.github.io/pytest-stochastic/guide/example/): one estimator, tested with progressively more declared
- [@stochastic_test](https://ddimmery.github.io/pytest-stochastic/guide/stochastic-test/): every decorator parameter
- [Early stopping](https://ddimmery.github.io/pytest-stochastic/guide/sequential/): the two guarantees, and what determines how many samples a test uses
- [Testing ML training](https://ddimmery.github.io/pytest-stochastic/guide/ml-training/): tests whose samples are training runs
- [Tune mode](https://ddimmery.github.io/pytest-stochastic/guide/tune-mode/): measuring a variance instead of deriving one
- [Concentration bounds](https://ddimmery.github.io/pytest-stochastic/bounds/): the mathematics behind the worst-case sample sizes
- [API reference](https://ddimmery.github.io/pytest-stochastic/api/): the complete API

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
