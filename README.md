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

Tests of random code usually come with a sample count and a tolerance that
somebody picked by feel. When one flakes, the fix is more samples or a wider
tolerance, and after a few rounds of that it passes whether or not the code is
right.

pytest-stochastic puts a guarantee where the guesswork was. You say what you know
about the statistic under test (its range, its variance, whatever you've got) and
how often you can live with a wrong verdict. The plugin works out how many samples
that takes, and stops as soon as the answer is clear.

## Install

```bash
pip install pytest-stochastic
```

Needs Python 3.11+, pytest 7.0+, NumPy 1.24+ and SciPy 1.10+. The plugin registers
itself with pytest; there's nothing to configure.

## A test

```python
from pytest_stochastic import stochastic_test

@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
def test_uniform_mean(rng):
    return rng.uniform(0, 1)
```

```
$ pytest test_example.py -v
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

As long as every sample really is in `[0, 1]`:

- if the mean is 0.5, the test fails at most once in 100 million runs
  (`failure_prob`, default 10⁻⁸);
- if the mean is off by `2 * atol` = 0.1 or more, it passes at most once in a
  thousand (`miss_prob`, default 10⁻³).

The function was called 157 times. The plugin checks its evidence after every
call and stops once the verdict is settled; 3,702 is the most it would ever draw.
A fixed-sample-size test of the same claim, sized by Hoeffding's inequality, draws
3,823 every time.

## Declaring more

You never pick a concentration inequality. You declare what you can justify
(`bounds`, `variance`, `sub_gaussian_param`, `moment_bound`, `symmetric`) and the
plugin uses the tightest of its nine bounds that applies. The more you can
declare, the fewer samples it needs. For the OLS slope estimator in the
[worked example](https://ddimmery.github.io/pytest-stochastic/guide/example/):

| Declared | Classical fixed sample size | Worst case | Typical run |
|---|--:|--:|--:|
| `bounds` | 75,886 | 73,076 | ~180 |
| `bounds` + `variance` | 1,245 | 153 | ~23 |
| `sub_gaussian_param` | 113 | 117 | ~16 |

`benchmarks/sample_counts.py` reproduces these and a dozen similar comparisons.

## If you don't know the variance

Mostly you don't need to. A test with `bounds` adapts to the spread of its
samples as it runs, which is why the first row above stops after about 180
samples and not 73,076. To bring the worst case down as well, have tune mode
measure the variance:

```bash
pytest --stochastic-tune
```

That profiles each test (50,000 samples by default) and writes an upper
confidence bound on its variance to `.stochastic.toml`. Commit the file and later
runs use it.

## Expensive samples

When each sample is a training run, the sample count is the whole cost:

```python
@stochastic_test(
    expected=0.90,        # claim: expected held-out accuracy is at least 90% ...
    atol=0.03,            # ... and a procedure at or below 84% must be caught
    bounds=(0, 1),
    side="greater",
    miss_prob=1e-2,       # a broken procedure slips through at most 1% of the time
)
def test_training_reaches_accuracy(rng):
    model = train(seed=int(rng.integers(2**32)))
    return evaluate(model)   # accuracy on held-out data, in [0, 1]
```

For a procedure that reaches about 95% accuracy this takes roughly 45 training
runs, or about 6 if you can also bound the run-to-run variance. Whether that's
affordable depends on what a run costs. The
[ML training guide](https://ddimmery.github.io/pytest-stochastic/guide/ml-training/)
covers the cheaper options, and what to do when none of them is cheap enough.

## Distributions

`@distributional_test` checks that outputs follow a reference distribution, with
a Kolmogorov-Smirnov (`"ks"`), chi-squared (`"chi2"`) or Anderson-Darling
(`"anderson"`) test:

```python
from pytest_stochastic import distributional_test
from scipy import stats

@distributional_test(reference=stats.norm(0, 1), test="ks", n_samples=10_000)
def test_standard_normal(rng):
    return rng.standard_normal()
```

## Documentation

The full documentation is at
[ddimmery.github.io/pytest-stochastic](https://ddimmery.github.io/pytest-stochastic/).
Why the project exists is in a blog post,
[Better testing through concentration](https://ddimmery.com/posts/pytest-stochastic/),
which predates early stopping, so its sample counts are out of date.

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
