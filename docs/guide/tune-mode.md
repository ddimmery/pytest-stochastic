# Tune mode

Declaring a variance tightens a test, but you probably don't know the variance of your test statistic, and deriving one for a unit test is overkill. Tune mode measures it:

```bash
pytest --stochastic-tune
```

This runs each stochastic test 50,000 times, computes an upper confidence bound on its variance, and writes the result to `.stochastic.toml`. Commit that file. Later runs load it and use the bound to lower the worst-case sample size.

!!! note "Do you need it?"

    Maybe not. With [early stopping](sequential.md), a test that declares `bounds` already adapts to the variance of its samples as it runs, so a typical run gains little from tuning. What tuning lowers is the worst case $n_{\max}$, which matters for tests that may land near the pass/fail threshold and for tests run with `sequential=False`. It also takes tens of thousands of calls per test, so it only suits cheap test functions. For expensive ones, declare a `variance` by hand if you can justify one.

## What it buys

Take a uniform-on-$[0,1]$ test with `bounds=(0, 1)`, `atol=0.05`, `failure_prob=1e-8` and no declared variance.

Untuned, only the bounds-based inequalities apply, and the worst case is $n_{\max} = 3{,}702$ (3,581 with `sequential=False`). The true variance is $1/12 \approx 0.083$. With 50,000 tune samples the upper confidence bound comes out at about 0.0997, and the worst case drops to $n_{\max} = 1{,}620$ (1,563 with `sequential=False`), a 56% reduction. A typical passing run uses about 190 samples either way, because early stopping had already adapted to the variance.

Tuning works by adding `variance_tuned` to the test's declared properties, which makes the variance-aware bounds applicable. The plugin evaluates all of them and takes the cheapest. Here that's Catoni's; tuned Bernstein would need 1,781.

## How it works

Tune mode calls each collected test exactly as a normal run would, fixtures and test methods included, only 50,000 times. `--stochastic-tune-samples` changes that number; more samples give a tighter bound and take longer:

```bash
pytest --stochastic-tune --stochastic-tune-samples 100000
```

From the samples it computes an upper confidence bound on the variance and stores it in `.stochastic.toml`, in the pytest root directory. On later runs, once pytest has collected the tests, the plugin adds the tuned variance to each test's declared properties.

### One profile per test

A decorated function can be collected as several tests (one per parametrization, per value of a parametrized fixture, per class that inherits it), and these can have entirely different distributions. So tune mode profiles every collected test separately and stores each profile under the test's pytest node ID:

```python
@pytest.mark.parametrize("noise", [0.01, 1.0])
@stochastic_test(expected=0.0, atol=0.05, bounds=(-1, 1))
def test_estimator(rng, noise):  # two tests, two profiles
    return noise * rng.uniform(-1, 1)
```

A run sizes the function with the largest tuned variance among the tests it collects, and only if every one of them has a profile. A parametrization added after tuning has an unknown variance, so the function then falls back to its declared properties and warns until it is re-tuned.

## The variance bound

The stored value is an upper confidence bound: larger than the true variance with high probability.

When the test declares `bounds=(a, b)` the bound is distribution-free, by the Maurer-Pontil (2009) self-bounding variance concentration. With probability at least $1 - \alpha$,

$$\sqrt{\text{Var}} \leq \sqrt{s^2} + (b-a)\sqrt{\frac{2\ln(1/\alpha)}{n-1}}$$

and the persisted value is the square of the right-hand side (`method = "maurer_pontil"`).

Without declared bounds, tune mode falls back to the chi-squared interval

$$\hat{\sigma}^2_{\text{upper}} = \frac{(n-1) \cdot s^2}{\chi^2_{\alpha}(n-1)}$$

which is exact only for Gaussian data. It is recorded with `method = "chi2_gaussian_approx"` so that the approximation is explicit.

### When a tuned variance is used

A tuned variance changes what the test guarantees, so it is used only when it is a rigorous bound for the test as currently written:

- the test declares `bounds`,
- the stored value was computed with the distribution-free method (`method = "maurer_pontil"`),
- the declared bounds are the ones the test had when it was tuned, and
- every test collected from the function has been profiled (see above).

Otherwise the entry is ignored and the test warns, when it runs, that it should be re-tuned. In particular, a Gaussian-approximation value is recorded for your information but never used to size a test. For non-Gaussian data it can understate the variance, and the test would silently lose its guarantee.

The tuned variance is applied by the pytest plugin, which knows what was collected. A decorated function called directly, outside pytest, always uses its declared properties.

The default confidence level is $\alpha = 10^{-8}$. A tuned test fails spuriously either when its concentration bound fails (probability $\leq$ `failure_prob`) or when the bound missed the true variance (probability $\leq \alpha$), so its total flakiness is at most `failure_prob` $+\ \alpha$.

## The .stochastic.toml file

After tuning, the file looks like this:

```toml
# Auto-generated by pytest-stochastic --stochastic-tune

[tests."tests.test_example.test_uniform_mean"]
bounds = [0.0, 1.0]
confidence = 1e-08
method = "maurer_pontil"
n_tune_samples = 50000
observed_range = [0.000012, 0.999987]
tuned_at = "2026-02-22T15:30:00+00:00"
variance = 0.09973

[tests."tests.test_example.test_uniform_mean"."variants"]
"tests/test_example.py::test_uniform_mean" = 0.09973
```

There is one entry per test function, keyed by its fully qualified name `{module}.{qualname}`. Each entry records:

| Field | Description |
|-------|-------------|
| `variants` | Upper confidence bound on the true variance of each profiled test, by pytest node ID |
| `variance` | The largest of those (for reference; a run looks up the tests it collects) |
| `observed_range` | `[min, max]` of observed samples |
| `n_tune_samples` | Number of samples used for tuning |
| `tuned_at` | ISO 8601 timestamp of when tuning was run |
| `confidence` | Failure budget of the variance bound itself |
| `method` | `"maurer_pontil"` (distribution-free, bounds declared) or `"chi2_gaussian_approx"` |
| `bounds` | The bounds the test declared when it was tuned (absent if none) |

### How profiles are matched

A profile is matched to a test in two steps, both exact. The entry is found by the fully qualified name of the test function (`{module}.{qualname}`, e.g. `tests.test_example.test_uniform_mean`), and within it the profile by the test's pytest node ID, e.g. `tests/test_example.py::test_uniform_mean[0.01]`. Nothing looser is accepted. A test that merely shares a name with a profiled one has its own distribution, and borrowing a variance would void its guarantee.

Node IDs are relative to the pytest root directory, the same directory `.stochastic.toml` lives in. Files written by versions that did not record `variants` are ignored, with the re-tune warning.

### Merging

Re-running `--stochastic-tune` merges results with existing data. Tests not included in the current run keep their previous profiles, so a single test or parametrization can be re-tuned on its own (`pytest --stochastic-tune -k ...`). If a function's `bounds` have changed, its old profiles are discarded, since they describe a different test.

## When to re-tune

Re-tune when you change a test function or the code it samples from, add a parametrization, or rename or move a test. A run warns about any test that has no usable profile.

```bash
pytest --stochastic-tune
git diff .stochastic.toml  # review what changed
git add .stochastic.toml && git commit -m "Re-tune stochastic tests"
```

Tune locally or in a dedicated CI job and commit the result. Ordinary CI runs just use the committed file.
