# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Fingerprints.** `@stochastic_test(..., fingerprint=True)` lets an expensive
  test pass after one run on a fixed seed while the code computes exactly what
  it computed when the full test last passed. The test function can take a
  `fingerprint` argument and record internal numbers with it (weights, a loss
  curve). Each recorded array is stored as a hash and a 16-number random
  projection, so a mismatch reports how far the numbers moved. Any difference
  runs the full test. `pytest --stochastic-update-fingerprints` runs the full
  tests and stores the fingerprints of those that pass in
  `.stochastic-fingerprints.json`. In `examples/test_training.py` the
  fingerprinted test takes 1 training run instead of 44.
- **Early stopping.** `@stochastic_test` now monitors anytime-valid evidence
  (test supermartingales: a betting process for `bounds`, sub-Gaussian and
  Catoni-type processes for `sub_gaussian_param`, `variance` and `moment_bound`)
  after every sample and stops as soon as the verdict is certified. At the
  default budgets passing tests use from about 7x fewer samples than the
  classical fixed sample size (data as noisy as the declared properties allow)
  to several hundred times fewer (low-noise data): e.g. the quick-start test
  takes ~190 samples instead of 3,823 and the OLS example with bounds only ~180
  instead of 75,886. The fixed-sample-size bound is kept as a cap.
  `benchmarks/sample_counts.py` reproduces the comparison.
  Expensive test functions are checked after every call, so no sample is drawn
  past the stopping point. Disable with `sequential=False`.
- **`miss_prob`**: an explicit bound on the probability of a *false pass* (the
  test passing although the mean is off by `2 * tol` or more), alongside
  `failure_prob` for false failures. Defaults to `max(failure_prob, 1e-3)`.
- **Chernoff-KL bound** (`chernoff_kl`): Hoeffding's inequality in its tight
  relative-entropy form, which uses where `expected` sits inside `bounds`
  (up to 3x fewer samples than Hoeffding for means near the edge of the range).
- **Fixtures, parametrization and test classes.** Stochastic and distributional
  tests can take any pytest arguments; everything except `rng` is resolved by
  pytest and passed to every call. Tune mode supports them too, and profiles
  every collected test (each parametrization, fixture parameter or inheriting
  class) separately: `.stochastic.toml` gains a `variants` table per function.
- **Runtime checks of the declared properties.** A sample outside the declared
  `bounds` raises the new `PropertyViolationError`; `NaN` and infinite return
  values raise `ValueError`. Previously both silently voided the guarantee.
- Zero-dimensional arrays and tensors are accepted as return values.
- The decorated test exposes `_stochastic_plan` and, after a run,
  `_stochastic_result` (verdict, samples used, worst case).
- New guides: *Early Stopping* and *Testing ML Training*, with a runnable
  neural-network example in `examples/test_training.py`.

### Removed

- The Maurer-Pontil post-hoc report (`maurer_pontil_effective_n`) and its
  registry entry. It was informational only; early stopping now delivers the
  saving it merely estimated.

### Fixed

- **`moment_bound=(p, M)` with `p > 2` gave no valid guarantee**: it was fed to
  the von Bahr-Esseen block construction, which holds only for `1 < p <= 2`. It
  is now used through the variance bound `M^(2/p)` it implies.
- **The symmetric ("anderson") bound did not control false passes.** It sized
  the test for the reduced support at `expected`, but a mean `2 * tol` away has
  a wider reduced support; the sample size now covers both.
- **Bentkus took the worst case over the unknown mean at 1/2**, which is not
  the worst case of the bound. It is now evaluated at the mean each tail event
  actually has, is valid for two-sided tests as well, and reduces to Hoeffding
  when no `expected` value is available.
- **A tuned variance could be used where it is not a rigorous bound**: values
  from the Gaussian-approximation method, or tuned under different `bounds`,
  were trusted, and a test that merely shared its name with a profiled test in
  another module could inherit that test's variance. A tuned variance is now
  applied only when the entry matches the function exactly, was computed by the
  distribution-free method under the same `bounds`, and covers every test
  collected from the function; otherwise the test warns and uses its declared
  properties. **Existing `.stochastic.toml` files must be re-generated** with
  `pytest --stochastic-tune`.
- `expected` outside the declared `bounds`, and non-finite `expected`, `atol`,
  `rtol`, `bounds`, `variance`, `sub_gaussian_param` or `moment_bound`, are
  rejected at import time instead of producing a meaningless test. (An
  `expected` beyond a bound by floating-point rounding only, such as
  `0.1 + 0.2` against `0.3`, is taken to be the bound.)
- The verbose report of a test that raised or was skipped no longer shows the
  details of whichever stochastic test ran before it.
- `.stochastic.toml` is written atomically, so an interrupted tune run cannot
  leave a truncated file behind.
- `@distributional_test(test="anderson")` raised `TypeError` on SciPy older
  than 1.17 (it passed an argument those versions do not have), although SciPy
  1.10+ is supported.
- **Catoni bound was statistically unsound.** The sample-size formula had
  incorrect exponents (scaling as ε^(-4/3) instead of ε^(-2) for p=2), producing
  a measured 16.5% false-failure rate against a 1% budget. It now uses Catoni's
  (2012) rate for p=2 and von Bahr-Esseen median-of-means blocks for 1 < p < 2,
  and the runtime estimator's tuning constant now depends on (n, M, δ) as the
  theorem requires.
- **Median-of-means block size was a factor of 2 too small** (per-block Chebyshev
  failure of exactly 1/2 makes the median argument vacuous); block size is now
  4σ²/ε², and the runtime estimator's block count matches the side-aware
  pre-allocation instead of hard-coding the two-sided constant.
- **The "anderson" bound dropped the two-sided union factor without
  justification** (true failure probability up to 2δ). It is now a legitimate
  reduced-range Hoeffding bound for symmetric distributions, exploiting that a
  distribution symmetric about its mean μ in [a, b] concentrates within
  μ ± min(b-μ, μ-a). Requires `expected` strictly inside `bounds`.
- **Bentkus used a non-citable constant** (e/√(2π) ≈ 1.08); it now uses the
  Bentkus (2004) constant e²/2, evaluates the binomial tail conservatively
  (floor instead of ceil), and verifies the inequality at the returned n.
  Honest savings vs. one-sided Hoeffding are ~5-10% (previously advertised
  as 20-40%).
- **Maurer-Pontil post-hoc check was O(n²)** (unusably slow at large n) and used
  a too-small log factor; it is now an O(n) vectorized scan with the theorem's
  intrinsic ln(2/δ) factor and a union bound over scanned prefixes.
- **`@distributional_test(test="anderson")` could never fail** at significance
  levels below 0.001 because scipy caps `anderson_ksamp` p-values to
  [0.001, 0.25]. Such configurations (including the former default,
  significance=1e-6) now raise `ConfigurationError` at import time.
- **Tuned-variance lookup never matched its keys** (stored keys contained a
  `.py` segment) and silently fell back to bare-function-name matching with
  cross-module collisions. Keys are now `{module}.{qualname}`, matched exactly,
  and non-finite tuned variances no longer crash bound selection at import.
- **`stochastic_rng` was not reproducible across runs** (it used the
  process-salted builtin `hash`); the seed is now a stable sha256 digest of the
  test node ID, matching the documented behavior.
- **The `stochastic` marker was never registered**, causing
  `PytestUnknownMarkWarning` in user suites (and errors under
  `--strict-markers`). It is now registered, and distributional tests are
  tagged too.
- **The tune-mode variance UCB used a chi-squared interval that is only exact
  for Gaussian data.** When a test declares `bounds`, the UCB is now the
  distribution-free Maurer-Pontil self-bounding interval; the chi-squared
  interval remains as an explicitly labeled Gaussian approximation otherwise.
  The UCB confidence (default now 1e-8) and method are recorded in
  `.stochastic.toml`, and `.stochastic.toml` is resolved relative to the pytest
  root directory rather than the process working directory.
- Documentation example sample sizes recomputed from the corrected formulas
  (e.g. the quick-start Hoeffding example is n=3,823, not n=185; the OLS
  bounds+variance example selects Bernstein with n=1,245).

### Changed

- **Sample counts vary from run to run** when early stopping is on (the
  default): the verbose report reads `[sequential, n=157/3702, ...]` (samples
  used / worst case). The seed still determines the verdict and the count.
- **`variance` alone now selects Catoni's M-estimator** instead of
  median-of-means (about 16x fewer samples under the same assumption), and
  Catoni is also considered when `bounds` and `variance` are both declared.
- With only `bounds` declared the worst case now usually comes from the
  mean-aware Bentkus bound rather than Hoeffding, so reported bound names and
  worst-case sample sizes differ from earlier versions.
- The sample-size formulas account for `miss_prob`; at the default it does not
  bind, and `sequential=False` reproduces the classical sizes.
- `_stochastic_n` on a decorated test is now the worst-case sample count.
- A tuned variance takes effect when pytest collects the tests rather than at
  import, so a decorated function called outside pytest never uses one.
- Median-of-means and Catoni tests now require more samples than before — the
  previous sample sizes did not actually deliver the declared failure
  probability.
- `@distributional_test(test="anderson")` requires
  `0.001 <= significance < 0.25`.
- Verbose reports now include distributional test details, mirroring stochastic
  tests.

## [0.1.0]

Initial release.

### Added

- `@stochastic_test` decorator — assert that a statistic's mean matches an
  expected value within tolerance, with a mathematically guaranteed flakiness
  bound.
- `@distributional_test` decorator — assert that outputs follow a reference
  distribution using Kolmogorov-Smirnov, chi-squared, or Anderson-Darling tests.
- Automatic bound selection across a registry of concentration inequalities:
  Hoeffding, Bernstein, tuned Bernstein, Bentkus, Anderson, Maurer-Pontil,
  sub-Gaussian, median-of-means, and Catoni. The framework evaluates every
  applicable bound and chooses the one requiring the fewest samples.
- One-sided tests (`side="greater"` / `side="less"`) with reduced sample sizes.
- Tune mode (`--stochastic-tune`) — empirically profile tests and persist a
  rigorous upper confidence bound on variance to `.stochastic.toml` for tighter
  bounds on subsequent runs. Sample count configurable via
  `--stochastic-tune-samples`.
- RNG injection — reproducible tests via automatic per-test seeding and optional
  `rng` parameter injection, with the seed reported on failure for replay.

[Unreleased]: https://github.com/ddimmery/pytest-stochastic/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ddimmery/pytest-stochastic/releases/tag/v0.1.0
