# Fingerprints

Early stopping gets a training test down to a few dozen runs. That's still a few dozen runs on every commit, including the commits that never touched the training code. A fingerprint skips them. The test trains once on a fixed seed, and if the result is exactly what it was when the full test last passed, the test passes.

## Turning it on

Add `fingerprint=True` and take a `fingerprint` argument. Call it with the internal numbers you want compared, such as the weights or the loss curve:

```python
@stochastic_test(
    expected=0.90,
    atol=0.03,
    bounds=(0.0, 1.0),
    side="greater",
    failure_prob=1e-8,
    miss_prob=1e-2,
    fingerprint=True,
)
def test_training_reaches_accuracy_fingerprinted(rng, fingerprint):
    model = train(rng)
    fingerprint(weights=model)
    return accuracy(model, rng)
```

Then store the fingerprint:

```bash
pytest --stochastic-update-fingerprints
```

This runs the full test. If it passes, the plugin trains on seed 0, records the weights and the returned accuracy, and writes them to `.stochastic-fingerprints.json` in the pytest root directory. Commit that file, the way you would a snapshot file.

From then on an ordinary run trains once and compares:

```
examples/test_training.py::test_training_reaches_accuracy PASSED [sequential, n=44/5081, observed=0.947614]
examples/test_training.py::test_training_reaches_accuracy_fingerprinted PASSED [fingerprint, n=1, distance=0]
```

That's one training run instead of 44.

## When something changes

If the numbers differ, the full test runs as usual and decides. You also get a warning naming the first array that moved. Changing the learning rate in `examples/test_training.py` from 0.5 to 0.45 gives:

```
examples/test_training.py::test_training_reaches_accuracy_fingerprinted PASSED [sequential, n=46/5081, observed=0.942609]

FingerprintWarning: examples/test_training.py::test_training_reaches_accuracy_fingerprinted:
the fingerprint changed (relative distance 0.31 at 'weights/0'), so the full test runs. If it
passes and the change is intended, run pytest --stochastic-update-fingerprints and commit
.stochastic-fingerprints.json.
```

So a regression is still caught on the commit that introduces it, at the price of the full test plus one run. CI never writes the file. You update it yourself, after the full test has passed with the new code.

The full test also runs when there is no stored fingerprint, when you change the claim (`expected`, the tolerances, `side`, the error budgets or the declared properties), and when you change what is recorded.

## What a match tells you

A match means the code computed the same numbers on the fingerprint seeds as it did when the full test passed. If the code computes the same thing on every seed, the full test's guarantee carries over unchanged. The fingerprint only checks a few seeds, though. A change that alters the result on some seeds but not on the ones checked goes unnoticed. If a change affects a fraction $r$ of seeds, a fingerprint seed misses it with a chance of about $1 - r$. Most changes to training code (a learning rate, a loss, a data pipeline) touch every seed, and one seed is enough to see them. `Fingerprint(seeds=3)` checks three seeds at the cost of three runs.

Record what the result depends on. The return value is always recorded. Internal numbers make the check much more sensitive: two different weight vectors rarely give exactly the same accuracy, but the accuracy alone can coincide.

## Distance

Each recorded array is stored as a SHA-256 hash and a 16-number random projection of it. The hash decides exact matches. The projection estimates how far apart two arrays are, as the relative distance

$$\frac{\lVert \text{new} - \text{old} \rVert}{\lVert \text{new} \rVert + \lVert \text{old} \rVert},$$

which lies between 0 and 1 and is typically estimated to within a third. The test reports the largest distance over all recorded arrays. Arrays that changed size, or have NaNs in new places, are infinitely far apart.

A fingerprint matches if every distance is at most `rtol`, by default `1e-9`. That absorbs floating-point rounding from reordered sums, which moves numbers by about `1e-16`, and nothing else. A real change moves them by far more: the learning rate above moved the weights by 0.31.

```python
from pytest_stochastic import Fingerprint

@stochastic_test(..., fingerprint=Fingerprint(seeds=1, rtol=1e-9))
```

Set `rtol=0` to require identical bytes.

## Reproducibility

A fingerprint only helps if the test function computes the same thing every time it gets the same seed. Draw all randomness from `rng` (see [RNG & reproducibility](rng.md)). Before storing a fingerprint the plugin computes it twice, and if the two disagree it warns and stores nothing.

On GPUs some kernels are nondeterministic. Turn on your framework's deterministic mode (`torch.use_deterministic_algorithms(True)`) or raise `rtol` to the size of the noise you see. The file records the Python and NumPy versions and the platform each fingerprint was made with. A different BLAS or a new library version can change the last bits of results, so a fingerprint made on your laptop may not match in CI. The test then runs in full, and you can update the fingerprint from CI's environment.

## The file

`.stochastic-fingerprints.json` has one line per test, keyed by the pytest node ID, so a diff or a merge conflict only touches the tests that changed. Re-running `--stochastic-update-fingerprints` rewrites only the entries whose fingerprint changed, and `-k` restricts it to some tests. Each parametrization has its own entry.

Fingerprints don't help with `@distributional_test`, in tune mode, or when you call the decorated function outside pytest. There the `fingerprint` argument is a function that does nothing, so the same test code runs everywhere.
