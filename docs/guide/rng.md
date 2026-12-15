# RNG injection & reproducibility

## The `rng` parameter

If your test function has a parameter named `rng`, the plugin passes it a seeded `numpy.random.Generator`:

```python
from pytest_stochastic import stochastic_test

@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1))
def test_uniform_mean(rng):
    return rng.uniform(0, 1)
```

The generator is `numpy.random.default_rng(seed)`. The seed is the decorator's `seed` argument if you gave one, and otherwise a fresh one from `numpy.random.SeedSequence`. Every call within a test run gets the same generator, so the calls draw from one stream and the whole run is determined by the seed. That includes where early stopping stops: a seeded test ends at the same sample with the same result every time.

The parameter is found by name, with `inspect.signature`. A function without it can use any source of randomness it likes, but then reproducing a failure is up to you:

```python
# RNG injected
def test_with_rng(rng):
    return rng.normal()

# No RNG injection
def test_without_rng():
    import random
    return random.random()
```

The global generators (`numpy.random.random()`, `random.random()`) aren't seeded by the plugin, so a test that uses them can't be replayed from the reported seed.

## Fixed seeds

Pass `seed` to the decorator to make a test fully deterministic:

```python
@stochastic_test(
    expected=0.5, atol=0.05, bounds=(0, 1), seed=42
)
def test_deterministic(rng):
    return rng.uniform(0, 1)
```

It then produces identical results on every run and every machine, given the same NumPy version.

Don't do this by default. With random seeds a test explores different random states from run to run, and the statistical guarantees are what keep its failure rate under control. Fix a seed when you're debugging.

## Seed reporting on failure

Without a fixed seed, a failing test reports the one it used:

```
FAILED [sequential, n=59/3702, seed=7291038456123]: observed mean 0.652 is
  incompatible with mean == 0.5 at failure_prob=1e-08 (expected=0.5, tol=0.05)
```

Add `seed=7291038456123` to the decorator to reproduce the failure.

## Seeding other libraries

When the code under test has its own source of randomness, such as a deep-learning framework or a simulator, derive its seed from the injected generator. Every call is then an independent draw, and failures stay reproducible:

```python
@stochastic_test(expected=0.9, atol=0.03, bounds=(0, 1), side="greater")
def test_training(rng):
    torch.manual_seed(int(rng.integers(2**63)))
    model = train()
    return evaluate(model)
```

Never hard-code a seed inside the test function. Every call would return the same value, and the test would confidently certify that one number instead of the distribution.

## The `stochastic_rng` fixture

For tests that don't use `@stochastic_test` but still want a seeded generator, the plugin provides a `stochastic_rng` fixture:

```python
def test_custom_logic(stochastic_rng):
    samples = [stochastic_rng.normal() for _ in range(100)]
    assert abs(sum(samples) / len(samples)) < 1.0
```

Its seed is a stable digest of the test's node ID (the first four bytes of `sha256(nodeid)`), so it is the same across runs and machines without your specifying anything. Python's builtin `hash()` wouldn't work here, because it is salted per process.
