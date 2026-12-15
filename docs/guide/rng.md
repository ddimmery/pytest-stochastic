# RNG Injection & Reproducibility

pytest-stochastic provides built-in RNG (random number generator) management for reproducible stochastic tests.

## How RNG Injection Works

If your test function's signature includes an `rng` parameter, the framework automatically injects a seeded `numpy.random.Generator`:

```python
from pytest_stochastic import stochastic_test

@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
def test_uniform_mean(rng):
    return rng.uniform(0, 1)
```

The framework:

1. Creates a `numpy.random.Generator` via `numpy.random.default_rng(seed)`
2. If `seed` is specified in the decorator, uses that seed
3. Otherwise, generates a random seed from `numpy.random.SeedSequence`
4. Passes the same generator to every call of your function within that test run

This means all calls share one RNG stream, producing a deterministic sequence for a given seed. The verdict and the reported number of samples depend only on that sequence, so a seeded test stops at the same sample with the same result on every run.

## Signature Detection

The framework inspects your function's signature using `inspect.signature`. If it finds a parameter named `rng`, injection is enabled:

```python
# RNG injected
def test_with_rng(rng):
    return rng.normal()

# No RNG injection
def test_without_rng():
    import random
    return random.random()
```

You are free to use any randomness source in functions without `rng`, but reproducibility on failure then depends on your own seed management.

## Fixed Seeds

Pass `seed` to the decorator for fully deterministic tests:

```python
@stochastic_test(
    expected=0.5, atol=0.05, bounds=(0, 1), seed=42
)
def test_deterministic(rng):
    return rng.uniform(0, 1)
```

This test will produce identical results on every run, on every machine (assuming the same NumPy version).

## Seed Reporting on Failure

When no fixed seed is specified and a test fails, the failure message includes the seed:

```
FAILED [sequential, n=59/3702, seed=7291038456123]: observed mean 0.652 is
  incompatible with mean == 0.5 at failure_prob=1e-08 (expected=0.5, tol=0.05)
```

You can reproduce the failure by adding `seed=7291038456123` to the decorator.

## Seeding Other Libraries

When the code under test has its own source of randomness &mdash; a deep-learning framework, a simulator &mdash; derive its seed from the injected generator, so that every call is an independent draw and failures stay reproducible:

```python
@stochastic_test(expected=0.9, atol=0.03, bounds=(0, 1), side="greater")
def test_training(rng):
    torch.manual_seed(int(rng.integers(2**63)))
    model = train()
    return evaluate(model)
```

Never hard-code a seed *inside* the test function: every call would then return the same value, and the test would confidently certify that one number instead of the distribution.

## The `stochastic_rng` Fixture

For tests that don't use the `@stochastic_test` decorator but still need a seeded RNG, the plugin provides a `stochastic_rng` pytest fixture:

```python
def test_custom_logic(stochastic_rng):
    samples = [stochastic_rng.normal() for _ in range(100)]
    assert abs(sum(samples) / len(samples)) < 1.0
```

The fixture's seed is a stable digest of the test's node ID (the first four bytes of `sha256(nodeid)`), so it is reproducible across runs and across machines without specifying a seed. (Python's builtin `hash()` would not work here &mdash; it is salted per process.)

## Best Practices

1. **Use `rng` injection** for all stochastic tests. It ensures reproducibility without manual seed management.

2. **Don't fix seeds in CI** unless you have a specific reason. Random seeds allow your tests to explore different random states across runs, while the statistical guarantees keep the failure rate controlled.

3. **Fix seeds for debugging.** When a test fails, copy the reported seed into the decorator to reproduce the exact failure.

4. **Avoid global RNG state.** Functions using `numpy.random.random()` (the legacy global RNG) or `random.random()` are not reproducible through the framework. Use the injected `rng` parameter instead.
