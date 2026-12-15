# pytest-stochastic

**Principled stochastic unit testing for pytest.**

Tests of random code usually come with a sample count and a tolerance that somebody picked by feel. When one flakes, the fix is more samples or a wider tolerance, and after a few rounds of that it passes whether or not the code is right.

pytest-stochastic puts a guarantee where the guesswork was. You say what you know about the statistic under test (its range, its variance, whatever you've got) and how often you can live with a wrong verdict. The plugin works out how many samples that takes, and stops as soon as the answer is clear.

```python
from pytest_stochastic import stochastic_test

@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
def test_uniform_mean(rng):
    return rng.uniform(0, 1)
```

```
test_example.py::test_uniform_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

As long as every sample really is in $[0, 1]$, this test fails a correct implementation at most once in 100 million runs, and passes one whose mean is off by 0.1 or more at most once in a thousand. Both rates are yours to set. This run needed 157 samples. A fixed-sample-size test of the same claim, sized by Hoeffding's inequality, draws 3,823 every time.

## Install

```bash
pip install pytest-stochastic
```

## Where to go next

- [Getting started](getting-started.md) goes through the test above and what it promises.
- The [worked example](guide/example.md) tests one estimator three times, declaring a little more each time.
- [Early stopping](guide/sequential.md) has the two guarantees in full, and what decides the sample count.
- [Testing ML training](guide/ml-training.md) is for expensive samples, and says when this stops being practical.
- [Tune mode](guide/tune-mode.md) measures a variance so you don't have to derive one.
- [@distributional_test](guide/distributional-test.md) checks a whole distribution instead of a mean.

Why any of this exists is in a blog post, [Better testing through concentration](https://ddimmery.com/posts/pytest-stochastic/). It predates early stopping, so its sample counts are out of date.
