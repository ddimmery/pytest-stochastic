# Configuration reference

Almost everything is configured on the decorators: see [`@stochastic_test`](guide/stochastic-test.md) and [`@distributional_test`](guide/distributional-test.md). This page lists the rest. Nothing needs to go in `pyproject.toml` or `pytest.ini`.

## CLI options

### `--stochastic-tune`

Runs [tune mode](guide/tune-mode.md): instead of running the tests, each `@stochastic_test` function is sampled to estimate a bound on its variance.

```bash
pytest --stochastic-tune
```

### `--stochastic-tune-samples N`

How many samples to collect per test while tuning. The default is 50,000.

```bash
pytest --stochastic-tune --stochastic-tune-samples 100000
```

### `--stochastic-update-fingerprints`

Runs tests that have `fingerprint=` set in full, and stores the [fingerprints](guide/fingerprints.md) of those that pass in `.stochastic-fingerprints.json`. Without it, such a test passes on its stored fingerprint when that matches, and otherwise runs in full. The file is never written.

```bash
pytest --stochastic-update-fingerprints
```

## Pytest markers

The plugin registers a `stochastic` marker (it shows up in `pytest --markers` and works with `--strict-markers`) and applies it to every `@stochastic_test` and `@distributional_test` function, so you can filter on it:

```bash
# Run only stochastic tests
pytest -m stochastic

# Skip stochastic tests
pytest -m "not stochastic"
```

## .stochastic.toml

The file tune mode writes. It lives in the pytest root directory (usually the project root) and is loaded automatically when present. Commit it, so that other developers and CI get the tuned parameters too. [Tune mode](guide/tune-mode.md#the-stochastictoml-file) describes its format and how re-tuning merges into it.

## .stochastic-fingerprints.json

The file `--stochastic-update-fingerprints` writes, in the pytest root directory. Commit it. [Fingerprints](guide/fingerprints.md#the-file) describes what it holds.

## The `stochastic_rng` fixture

A seeded `numpy.random.Generator` for tests that don't use the decorators. The seed is derived from the test's node ID, so it is the same on every run and every machine. See [RNG & reproducibility](guide/rng.md#the-stochastic_rng-fixture).

## Verbose output

With `pytest -v`, each stochastic test reports how it was decided:

```
test_example.py::test_mean PASSED [sequential, n=157/3702, observed=0.50796]
```

[`@stochastic_test`](guide/stochastic-test.md#verbose-output) explains how to read this line and what a failure reports.

## Error handling

Configuration errors are raised at import time, when the decorator is applied, so a misconfigured test fails at collection:

| Error | Cause |
|-------|-------|
| `InvalidToleranceError` | Both `atol` and `rtol` are zero, negative or non-finite values |
| `InvalidPropertyError` | Invalid property values (negative or non-finite variance, bad bounds, `expected` outside `bounds`, bad `side`, `failure_prob` or `miss_prob` out of range, etc.) |
| `NoApplicableBoundError` | No concentration bound matches the declared properties |
| `ConfigurationError` | Invalid `@distributional_test` configuration (unknown test, bad significance, etc.); also the base class of the errors above |

Problems with the samples themselves are raised while the test runs, and fail it:

| Error | Cause |
|-------|-------|
| `PropertyViolationError` | A sample lies outside the declared `bounds`. Every guarantee is conditional on the declared properties, so the test cannot continue. |
| `TypeError` | The test function returned something other than a numeric scalar |
| `ValueError` | The test function returned `NaN` or an infinite value |
| `RuntimeError` | The test function raised; the message names the call and chains the original exception |
