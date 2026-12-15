# pytest-stochastic

**Principled stochastic unit testing for pytest.**

Sooner or later most software has some randomness in it, and tests of random functions are frustrating to write. You draw 1,000 samples[^round], assert that their mean is the right value to within a tolerance picked by feel, watch the test pass, and move on. Three months later it fails on an unrelated change and nobody can say why.

The usual responses are to

- crank up the sample count until the failures stop,
- widen the tolerance until the test is effectively vacuous, or
- mark the test as flaky, or hard-code a seed that happens to pass, and move on.

These are symptoms of one problem: there is no principled connection between the statistical properties of the test and the sample count and tolerance chosen for it.

[^round]: Why 1,000? Because it is a nice round number, and nice round numbers are inherently trustworthy.

The cost of that is easy to miss, because the failure is silent. A test with a too-wide tolerance or a too-small sample count happily passes code that is subtly wrong, and you feel confident anyway, because a test exists that supposedly verifies the behaviour. This matters more when an AI assistant writes the code. The loop of writing, running the tests and fixing what they catch only converges on working software if the tests can tell right from wrong, and "this test is flaky, I'll raise the tolerance" is as tempting to a model as it is to a person.

## The idea

pytest-stochastic makes the connection between a test and its statistical guarantee explicit. You declare what you know about your test statistic (its bounds, its variance, a sub-Gaussian parameter, whatever you've got) and how often you can live with the test being wrong. The framework does the rest: it works out how many samples that could take, draws them, and stops as soon as the evidence is conclusive.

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
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

That `failure_prob=1e-8` is a guarantee, given the invariants you declared: so long as every sample really does lie in $[0, 1]$, a correct implementation fails this test less than once in 100 million runs. (It is also the default, so you can leave it out.)

There is a second guarantee, and it is the one a hand-rolled test never has. A broken implementation, one whose mean is off by twice the tolerance or more, passes with probability at most `miss_prob`, which defaults to $10^{-3}$. The tolerance is still yours to choose, but it now says exactly which errors the test is guaranteed to catch.

This run took 157 samples to certify that the mean is neither below 0.4 nor above 0.6. The 3,702 is the worst case, where the tightest applicable [concentration inequality](https://en.wikipedia.org/wiki/Concentration_inequality) in a registry of nine would settle the matter if the evidence had stayed inconclusive that long. A classical fixed-sample-size test of the same claim, sized with [Hoeffding's inequality](https://en.wikipedia.org/wiki/Hoeffding%27s_inequality), draws 3,823 samples every time.

## Say what you know

You do not have to work out which concentration inequality fits your test. You state the assumptions you can justify, and the framework uses the tightest bound they support.

If you only know the range of your statistic, the worst case is sized for the largest variance that range allows. Declare the variance and bounds that use it take over, often much tighter. Know the [sub-Gaussian](https://en.wikipedia.org/wiki/Sub-Gaussian_distribution) parameter and you can do better still. The [worked example](guide/example.md) tests an OLS slope estimator three ways:

| Declared | Classical fixed sample size | Worst case | Typical run |
|---|--:|--:|--:|
| `bounds` | 75,886 | 73,076 | ~180 |
| `bounds` + `variance` | 1,245 | 153 | ~23 |
| `sub_gaussian_param` | 113 | 117 | ~16 |

All three rows carry the same probabilistic guarantee. The classical column falls by nearly three orders of magnitude as more is declared. The last column shows what [early stopping](guide/sequential.md) adds: even with nothing but bounds, the evidence adapts to the spread the samples actually have, so the test rarely goes anywhere near its worst case.

## But I don't know my variance

Nor should you have to. Deriving a variance analytically for the sake of a unit test is overkill.

Most of the time `bounds` are enough. A bounded test learns the spread of its samples as it runs, which is why the first row above stops after about 180 samples rather than 73,076.

For the worst case there is tune mode:

```bash
pytest --stochastic-tune
```

This profiles each test empirically (50,000 samples by default), computes an upper confidence bound on its variance, and writes the result to `.stochastic.toml`. Commit that file and subsequent runs use it automatically: the worst case of the uniform test above drops from 3,702 samples to about 1,600. See [Tune mode](guide/tune-mode.md).

## What else

- A [`@distributional_test`](guide/distributional-test.md) decorator for goodness-of-fit testing: Kolmogorov-Smirnov, chi-squared or Anderson-Darling against a reference distribution.
- [RNG injection](guide/rng.md), with the seed reported on failure so that a failing run can be reproduced.
- Plain pytest. Fixtures, parametrization and test classes work as usual.
- Checked assumptions. A sample outside the declared `bounds`, or a `NaN`, fails the test instead of silently voiding the guarantee.
- Sensible error messages when you misconfigure things, raised at import time rather than halfway through a run.

## Why bother

Ad-hoc thresholds and magic sample counts are technical debt that compounds quietly. This is an attempt to do better, and it helps most when individual evaluations are cheap: you get faster, more reliable tests, or at least a clear view of the trade-off between the two.

When each evaluation is expensive, the arithmetic is less kind. If one sample is a neural network trained to convergence, the claim tested in [Testing ML training](guide/ml-training.md) takes about 45 training runs with nothing but bounds declared, which is close to the fewest any valid test could use on that information, and about 6 once the run-to-run variance is bounded as well. Early stopping means no run is spent after the verdict is certain, but tens of training runs can still be more than a test suite can afford. That guide covers the alternatives, and says plainly what a fixed seed does and does not test.

None of this is new mathematics. Concentration inequalities and test martingales are standard tools; the plugin packages them so that a test can state its assumptions and get its guarantee. The longer story of why it exists is in the writeup, [Better testing through concentration](https://ddimmery.com/posts/pytest-stochastic/). It was written before early stopping was added, so the sample counts it quotes differ from the ones on these pages.

## Installation

```bash
pip install pytest-stochastic
```

## Next steps

- [Getting started](getting-started.md): installation and your first test
- [Worked example](guide/example.md): one estimator, tested with progressively more declared
- [@stochastic_test](guide/stochastic-test.md): every decorator parameter
- [Early stopping](guide/sequential.md): the two guarantees, and what determines how many samples a test uses
- [Testing ML training](guide/ml-training.md): tests whose samples are training runs
- [Tune mode](guide/tune-mode.md): measuring a variance instead of deriving one
- [Concentration bounds](bounds.md): the mathematics behind the worst-case sample sizes
