# Tune mode

A declared variance tightens a test, but you probably do not know the variance of your test statistic, and deriving one analytically for the sake of a unit test is overkill. Tune mode measures it instead. `pytest --stochastic-tune` profiles each stochastic test empirically, computes an upper confidence bound on its variance, and writes the result to `.stochastic.toml`. Commit that file, and subsequent runs use the bound automatically to lower the worst-case sample size.

!!! note "Do you need it?"

    With [early stopping](sequential.md), a test that declares `bounds` already adapts to the variance of its samples as it runs, so its *typical* sample count gains little from tuning. Tune mode lowers the *worst case* $n_{\max}$ &mdash; which matters for tests that may land near the pass/fail threshold and for tests run with `sequential=False`. It profiles each test with tens of thousands of calls, so it suits cheap test functions; for expensive ones, declare a `variance` by hand if you can justify one.

## Quick start

```bash
# Run tuning
pytest --stochastic-tune

# Normal test run now uses discovered parameters
pytest
```

## How it works

1. **Profiling:** Each collected `@stochastic_test` test is called 50,000 times (configurable) to collect samples
2. **Variance UCB:** An upper confidence bound on the true variance is computed &mdash; distribution-free when the test declares `bounds`
3. **Persistence:** Results are written to `.stochastic.toml` in the pytest root directory
4. **Automatic loading:** On subsequent runs, once pytest has collected the tests, the plugin adds the tuned variance to the declared properties as `variance_tuned`, which enables the variance-aware bounds (Catoni and tuned Bernstein) and informs early stopping

Fixtures and test methods are supported: tune mode calls the test function exactly as a normal run would.

### One profile per test

A decorated function can be collected as several tests &mdash; one per parametrization, per value of a parametrized fixture, per class that inherits it &mdash; and these can have entirely different distributions. Tune mode therefore profiles every collected test separately and stores each profile under the test's pytest node ID:

```python
@pytest.mark.parametrize("noise", [0.01, 1.0])
@stochastic_test(expected=0.0, atol=0.05, bounds=(-1, 1))
def test_estimator(rng, noise):  # two tests, two profiles
    return noise * rng.uniform(-1, 1)
```

A run sizes the function with the largest tuned variance among the tests it collects, and only if **every** one of them has a profile. A parametrization added after tuning has an unknown variance, so the function then falls back to its declared properties and warns until it is re-tuned.

## The variance UCB

The upper confidence bound ensures the discovered variance is conservative (larger than the true variance with high probability).

When the test declares `bounds=(a, b)` the UCB is **distribution-free**, via the Maurer-Pontil (2009) self-bounding variance concentration: with probability at least $1 - \alpha$,

$$\sqrt{\text{Var}} \leq \sqrt{s^2} + (b-a)\sqrt{\frac{2\ln(1/\alpha)}{n-1}}$$

so the persisted value is the square of the right-hand side (`method = "maurer_pontil"`).

When no bounds are declared, tune mode falls back to the chi-squared interval

$$\hat{\sigma}^2_{\text{upper}} = \frac{(n-1) \cdot s^2}{\chi^2_{\alpha}(n-1)}$$

which is exact only for Gaussian data &mdash; it is recorded with `method = "chi2_gaussian_approx"` to make the approximation explicit.

### When a tuned variance is used

A tuned variance changes what the test guarantees, so it is used only when it is a rigorous bound for the test as currently written:

- the test declares `bounds`,
- the stored value was computed with the distribution-free method (`method = "maurer_pontil"`),
- the declared bounds are the ones the test had when it was tuned, and
- every test collected from the function has been profiled (see above).

Otherwise the entry is ignored and the test warns, when it runs, that it should be re-tuned. In particular a Gaussian-approximation value is recorded for your information but never used to size a test: for non-Gaussian data it can understate the variance, and the test would silently lose its guarantee.

The tuned variance is applied by the pytest plugin, which knows what was collected. A decorated function called directly, outside pytest, always uses its declared properties.

The default confidence level is $\alpha = 10^{-8}$. Because a tuned test fails spuriously either when its concentration bound fails (probability $\leq$ `failure_prob`) or when the UCB missed the true variance (probability $\leq \alpha$), the total flakiness of a tuned test is at most `failure_prob` $+\ \alpha$.

## CLI options

### `--stochastic-tune`

Enable tune mode. Stochastic tests are profiled instead of being run normally.

```bash
pytest --stochastic-tune
```

### `--stochastic-tune-samples`

Number of samples per test during tuning. Default: 50,000.

```bash
pytest --stochastic-tune --stochastic-tune-samples 100000
```

More samples produce a tighter variance UCB but take longer.

## The .stochastic.toml file

After tuning, the file looks like:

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
| `confidence` | Failure budget of the variance UCB itself |
| `method` | `"maurer_pontil"` (distribution-free, bounds declared) or `"chi2_gaussian_approx"` |
| `bounds` | The bounds the test declared when it was tuned (absent if none) |

### Merging behavior

Re-running `--stochastic-tune` merges results with existing data. Tests not included in the current run keep their previous profiles, so a single test or parametrization can be re-tuned on its own (`pytest --stochastic-tune -k ...`). If a function's `bounds` have changed, its old profiles are discarded: they describe a different test.

## How tuned parameters improve tests

Consider a uniform-on-$[0,1]$ test with `bounds=(0, 1)` and no declared variance:

- **Without tuning:** only bounds-based inequalities apply. For `atol=0.05` and `failure_prob=1e-8` the worst case is $n_{\max} = 3{,}702$ (3,581 with `sequential=False`).
- **With tuning:** The true variance is $1/12 \approx 0.083$; with 50,000 tune samples the distribution-free UCB comes out $\approx 0.0997$, and the worst case drops to $n_{\max} = 1{,}620$ (1,563 with `sequential=False`) &mdash; a 56% reduction.

The key: tuning adds `variance_tuned` to the property set, which makes the variance-aware bounds applicable. The framework evaluates all of them and takes the cheapest (here Catoni's; tuned Bernstein would need 1,781).

The number of samples a typical passing run uses is about 190 either way: early stopping had already adapted to the variance.

## Workflow

### Initial setup

```bash
# 1. Write tests with bounds
# 2. Run tuning to discover variance
pytest --stochastic-tune

# 3. Commit .stochastic.toml
git add .stochastic.toml
git commit -m "Add tuned stochastic test parameters"
```

### Periodic re-tuning

Re-tune when:

- You change the test function's implementation
- You update the distribution being tested
- You add a parametrization, or rename or move a test (the run warns that a test has not been profiled)
- You want tighter bounds after a code change

```bash
pytest --stochastic-tune
git diff .stochastic.toml  # Review changes
git add .stochastic.toml && git commit -m "Re-tune stochastic tests"
```

### CI integration

Run tuning locally or in a dedicated CI job, then commit the results. Normal CI runs use the committed `.stochastic.toml` automatically.

## Test key matching

A profile is matched to a test in two steps, both exact. The entry is found by the fully qualified name of the test function &mdash; `{module}.{qualname}`, e.g. `tests.test_example.test_uniform_mean` &mdash; and, within it, the profile by the test's pytest node ID, e.g. `tests/test_example.py::test_uniform_mean[0.01]`. Nothing looser is accepted: a test that merely shares a name with a profiled one has its own distribution, and borrowing a variance would void its guarantee.

Node IDs are relative to the pytest root directory, the same directory `.stochastic.toml` lives in. Files written by versions that did not record `variants` are ignored (with the re-tune warning).
