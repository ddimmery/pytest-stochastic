# Making expensive stochastic tests cheaper: what works, what doesn't

This is the synthesis of six investigation threads into cutting the wall time of
stochastic tests whose samples are expensive. The canonical case is "training
this model reaches the known correct solution", where one sample is one full
training run. The constraint throughout is that the test's two guarantees
(`failure_prob` for false failures, `miss_prob` for false passes) must still
hold.

Each thread's notes, scripts and outputs are in its own directory; every number
below comes from one of them. The shared problems are in `problems.py` (a
two-moons MLP, minibatch SGD on linear regression with a known solution, a
Metropolis sampler with a known mean). What the current framework spends on
them is in `BRIEF.md`.

| Thread | Directory |
|---|---|
| Literature survey | `literature/` |
| Follow-up: function-independent levers, stacked; cross-commit monitoring | `stack/` |
| Lower bounds, e-process design, claim design | `limits/` |
| Multilevel / multi-fidelity / randomised truncation | `multifidelity/` |
| Control variates and other variance reduction | `variance_reduction/` |
| Batching, parallelism, shared replicates, caching | `throughput/` |
| Evidence inside a run, stopping runs early | `within_run/` |

## The short answer

Wall time is (number of runs) × (time per run) ÷ (runs in parallel). The three
factors behave very differently.

1. **Runs in parallel: orders of magnitude, with no new assumption.** This is
   the one lever that is large, general and costs nothing in validity. Give
   replicate *i* its own seed stream and let the unchanged sequential test read
   replicates in index order. The verdict and sample count are then identical
   to the serial test, however the replicates were computed. The run count is
   predictable enough to launch it in one round. That turns 44, 142 and 79
   serial runs into one round each on the three problems: 44×, 142× and 79×
   less wall time, given that many workers. With 64 workers it is 39–58×.
2. **Number of runs: near its floor already.** With only `bounds` declared, no
   valid test can pass with fewer than about ln(1/`miss_prob`)/r full runs,
   where r is the rate of catastrophic runs it must rule out. The current
   e-processes are within 15% of that floor, and within 2× of the
   corresponding floor under a declared variance. No method in the literature
   beats it with side information, and none of our prototypes did. Control
   variates, multilevel Monte Carlo, learned proxies and randomised truncation
   all hit it. Big reductions in runs come only from **a different claim** or
   **a trusted assumption**, such as a declared variance (moons: 44 → 4 runs).
3. **Time per run: worth 1.3–6× in general and ~100× where the procedure can
   certify its own progress.** A run can stop as soon as the value it would
   have produced is pinned down. That happens through a convergence
   certificate (gradient norm over strong convexity: 110× on a ridge solver),
   or through a claim phrased as "reaches the target by step T" (80–150× on
   linear regression). Neural-network training has no such certificate.
   Without one, stopping a run early needs a trusted statement about the rest
   of training, and that statement fails on exactly the runs the test exists
   to catch.

On the canonical example, then, the orders of magnitude come from parallel
hardware, from stating the claim well, and from certificates where the
procedure has them. Variance reduction from intermediate results is not
competitive. The rest of this report says why, with the numbers.

## Follow-up: stacking levers that don't depend on the function

Certificates and strong proxies depend too much on the procedure under test.
`stack/` measures only levers that use nothing but the claim, the
declarations and the outcome stream, stacked. Details and validity are in
`stack/NOTES.md`.

Runs to pass a healthy test, cumulative:

| Lever | Moons | Linear regression | Sampler | Battery median | Costs |
|---|--:|--:|--:|--:|---|
| Today | 44.0 | 141.9 | 78.7 | 1× | |
| Cap-heavy betting prior, Cantelli family | 39.6 | 126.8 | 70.4 | 1.1× | nothing (opt-in; noisy outcomes cost 7–21% more) |
| `miss_prob` = 0.1 per CI run, fresh seeds | 20.3 | 64.6 | 36.3 | 2.2× | a persisting bug survives *k* CI runs w.p. ≤ 0.1^*k* |
| Clip at 10 tolerances | 7.0 | 7.0 | 11.7 | 6.2× | a pass rules out collapse rates ≥ ~30% instead of ≥ ~10% |
| Tuned variance | 2.0 | 1.0 | 2.4 | 21× | trusted; failed on broken code (26% false passes) |

The factors are nearly identical across the three problems and a battery of
nine outcome distributions. With bounds only, the run count depends on the
claim and `miss_prob`, not on the function.

Two further multipliers stack on any row:

- several claims sharing each run (2.2–3.3×);
- parallel workers.

**Monitoring across commits** is the one general lever that reaches an order
of magnitude with bounds only and no claim change. It changes the kind of
guarantee instead: each commit contributes *k* runs to one cross-commit
e-detector. The detector is valid when commits differ arbitrarily, as long
as each one is OK: P(false alarm within N runs) ≤ Nα. A bug is detected some
commits after it lands.

| | Runs per commit | vs certifying each commit | Detection delay (median, commits) |
|---|--:|--:|--:|
| Moons MLP | 1 / 2 / 4 | 44× / 22× / 11× | 36 / 18 / 9 |
| Linear regression | 1 / 2 / 4 | 142× / 71× / 35× | 19 / 10 / 5 |
| Metropolis sampler | 1 / 2 / 4 | 79× / 39× / 20× | 168 / 84 / 42 |

No false alarms occurred in 200 histories each. At a measurable level, with
α = 1e-3 and every run on the OK boundary, the false-alarm rates were
0.02–0.08 against a bound of 0.2.

The following sections are the original six-thread synthesis.

## 1. Throughput (`throughput/`)

**The rule.** Replicate *i* is computed only from
`SeedSequence(seed, spawn_key=(i,))`. `SequentialTest` consumes replicates in
index order, one sample at a time, exactly as now. Consequences:

- The verdict and *n* do not depend on batch size, number of workers,
  completion order or round schedule. The schedule may even depend on the
  data, because replicates past the stopping point are never looked at.
  `check_engine.py` checks this across 40 seeds × 8 ways of computing
  replicates (serial, batches of 1/3/8/64, a planned first round, 2 processes,
  8 threads).
- The runtime's rule for errors carries over unchanged: an error in a replicate
  past the stopping point is ignored, and one before it is raised.
- Consuming replicates in *completion* order would not be valid when run time
  depends on the outcome, for instance when diverging runs finish fast.
- A given seed then produces different values than today, so this should be
  opt-in.

**Round planning.** With parallel capacity, rounds matter, not runs, and the
run count is nearly deterministic (moons healthy: 42–46 over 30 seeds). Two
quantities make one-round verdicts likely without touching validity:

- The earliest *n* at which a pass is possible at all: 31, 130 and 77 for the
  three problems.
- *n*(x̂), the count at which the test would certify if every replicate scored
  a pilot or tuned mean. It is within 1–4% of the real count.

Launching 1.1·*n*(x̂) in the first round decided all 180 healthy test runs in
one round, at a cost of 1.07–1.5× the serial replicate count. Broken code took
1–3 rounds. A bootstrap quantile undershoots: it decided in one round as
rarely as 30% of the time.

**Vectorising** (K replicates in one array program, the vmap pattern) pays in
proportion to per-call overhead. On one CPU core:

| Problem | Speed-up per replicate |
|---|---|
| Metropolis sampler, K = 256 | 11–14× |
| Linear regression | 5–6× |
| Moons MLP (compute-bound) | 0.8–1.4× |

A GPU could not be measured here.

**Worker pools** gave 1.6–1.8× with 2 processes on compute-bound work. On
latency-bound work, 64 threads gave 33× for a pass and 26× for a fail, against
ideals of 45× and 34×.

**Several claims on one run.** Each claim keeps its own guarantee unchanged; a
false fail needs a union bound across claims, a false pass does not. Four
claims on one moons run (accuracy, Brier score, training loss, weight norm)
cost 2.2× less than four separate tests when healthy, and 3.0–3.3× less when
broken.

**Caching replicates across CI runs** keyed on a code fingerprint is a CI
policy, not a statistical gain. A false pass sticks until the code changes, and
an incomplete fingerprint let a bug in an uncovered helper pass in the demo.

## 2. How many runs a valid test needs (`limits/`, `literature/`)

**The floor.** Suppose every run scores *x* and some distribution allowed by
the null and the declarations puts mass *p\** on *x*. Then any valid test needs
*n* ≥ ln(1/level)/ln(1/*p\**) runs. With bounds only, *p\** = (*m*−*a*)/(*x*−*a*)
for `side="greater"` (and mirror images otherwise). With a declared variance
σ², Cantelli's inequality gives *p\** = σ²/(σ²+*d*²). The KL-based bound on the
expected stopping time (Agrawal, Ram & Ramdas, arXiv:2504.19952) lands within a
few percent of this on all three problems. Coin betting is optimal among
e-processes for bounded means (Clerico, arXiv:2412.02640).

| Problem (healthy / broken) | Floor, bounds | Framework | Floor, variance | Framework |
|---|---|---|---|---|
| Moons MLP | 39 / 34 | 44.0 / 37.3 | 2 / 10 | 4.1 / 18.5 |
| Linear regression | 124 / 18 | 141.9 / 19.4 | 1 / 4 | 2.0 / 5.3 |
| Metropolis sampler | 68 / 157 | 78.7 / 174.6 | 3 / 7 | 6.2 / 10.3 |

**Why side information cannot get below the floor without assumptions.** The
floor's worst case is a procedure that collapses on a fraction of seeds. Any
run is evidence about its own seed only, and a collapse that happens late in
training is invisible to truncated runs, proxies and auxiliaries. The
multi-fidelity thread proves the floor for any design that uses truncated runs
under checked assumptions. The within-run thread shows the same for evidence
inside runs.

**Small improvements to the e-processes that are available now:**

- **A Cantelli family whenever a variance is declared.** The per-sample factor
  is ((*y*+*u*)₊)²/(σ²+*u*²). It is valid because
  E[(*y*+*u*)₊²] ≤ Var(*y*) + *u*² under the null; a linear program over all
  distributions gives a worst case of exactly 1. It reaches the variance floor
  on concentrated data. Added with equal weight to the existing families, it
  takes passing tests from 4.1 → 3.0, 2.0 → 1.4 and 6.2 → 4.0 runs, and costs
  at most 5% on noisy tests that declare only a variance. This is the one
  change to the default engine the investigation recommends.
- **More prior weight on the largest bet (bounds only)** reaches the floor
  (44 → 38.8, 142 → 124, 79 → 69). It costs cheap, noisy tests 7–21%, so it
  should be an opt-in for expensive tests.
- **A purely data-driven bet (GRAPA)** is unsafe as a default. One sample at
  the edge of the range bankrupts it, and Bernoulli data then run to the cap.

**Claim design moves the run count more than anything else.** Each of these
changes the claim or adds an assumption; none is a free win.

- The run count is about ln(1/β)/*r*, where *r* is the smallest catastrophe
  rate the test must catch. At β = 0.01, *r* = 0.04 needs 113 runs and
  *r* = 0.7 needs 4.
- Widen the tolerance. For moons, 0.92 ± 0.02 needs 62 runs, 0.85 ± 0.05
  needs 20 and 0.80 ± 0.10 needs 11.
- Raise `miss_prob`: 1e-3, 1e-2 and 0.1 need 58, 39 and 20 runs.
- **Clip in code, never only in the declaration.** Declaring
  `bounds=(0, 0.1)` for the linear-regression distance without clipping is
  invalid: the runtime check only catches the violations it happens to draw.
  A procedure diverging on 3.7% of seeds passed 65% of the time against
  `miss_prob=0.01`. Writing `min(dist, 0.1)` in the test is valid and takes a
  passing test from 142 runs to 11. A pass then only rules out divergence on
  at least 38% of seeds.
- A declared variance moves the moons floor from 39 runs to 2. One run can be
  enough with a sub-Gaussian parameter when *d*/σ ≥ 3.
- Never average *k* runs into one sample. It multiplies the runs needed by
  *k*.
- A claim about the median run instead of the mean needs about 7 runs instead
  of 37 at β = 0.01, with no assumption (Howard & Ramdas, Bernoulli 2022). It
  is a weaker claim and is blind to rare collapses.

## 3. Using intermediate results

### 3a. As variance reduction: not competitive (`variance_reduction/`, `multifidelity/`)

Every scheme can be made valid:

- **Control variates** X − cᵢ(Z − E Z), with cᵢ fitted only on earlier
  replicates. The adjusted range is known before each sample, so the bet is
  capped by it.
- **Antithetic, stratified and randomised quasi-Monte Carlo blocks**, with each
  block counted as one replicate.
- **Multilevel designs**, combining per-level e-processes through the
  infimum over splits of the null.
- **Randomised truncation** (Rhee–Glynn).
- **Learned proxies corrected by randomised full runs.**

Exact checks and simulated error rates support all of them (3.7–7.7% against a
10% budget). None helps on the shared problems.

- **With bounds only (0.95–1.0×).** All six tests are limited by the declared
  range, not by variance. Betting then grows at about gap/range whatever the
  variance, and adjustments widen the range a little.
- **With a declared variance (1.2–1.4×).** Rao-Blackwellising the sampler's
  average gives 1.06×.
- **Truncated runs as a proxy.** Checkpoint correlations with the final metric
  are low (moons 0.82 at half way, linear regression ~0 because it is at
  stationarity, the sampler 0.61 at half way). Corrections f_L − f_l are
  noisier than f_L itself. The best estimator of each kind (multilevel,
  control variate, Rhee–Glynn), even with oracle coefficients, saves nothing.
  A ridge predictor on the early loss curve (R² = 0.51 at 5% of the cost)
  saves at most 1.4–1.6×. Rhee–Glynn single-term estimators have 70–500× the
  standard deviation of f_L.
- **The literature agrees.** Two-fidelity control variates (Peherstorfer,
  Willcox & Gunzburger 2018) need correlation ≥ 0.949 for 10× and ≥ 0.995 for
  100×, even with a free proxy. Prediction-powered methods can lose to
  gold-only estimation at small *n* (Mani et al., arXiv:2505.20178).

Large gains appear only when the test is limited by variance (a trusted
variance and a tolerance tight relative to the run-to-run spread) *and* the
coupling is strong:

- In a synthetic sweep a control variate gives 1/(1−ρ²): 100× at ρ = 0.999.
- **Regression tests under common random numbers** (the new code against a
  reference on the same seeds): the variance of the difference drops ~110× on
  moons and linear regression. Pairs needed fall from 228 to 5.3 and from 40
  to 3.2.
- A linearised-SGD surrogate is a control variate with r = 0.96, for 13× less
  variance.

Both rest on a trusted statement about how *broken* code behaves:

- A residual variance profiled on healthy code gave a 27% false-pass rate
  against a 10% budget once a bug broke the coupling. Under common random
  numbers that is the natural failure mode.
- An auxiliary whose mean holds only for the target distribution, not for the
  injected inputs, let the broken sampler pass every time.

### 3b. As a trusted statement about the rest of training (`multifidelity/`)

Declare that the metric moves by at most a stated range after checkpoint *l*,
for example "f₃₀₀ − f₁₀ ∈ [0, 0.25]". It is checked on every full run and
trusted for truncated ones. The multilevel test then costs 7.5× fewer steps on
moons (54 truncated + 3 full runs), 6.5× on linear regression and 2.1× on the
sampler.

The exposure is the floor's worst case. With a late collapse on 11% of seeds,
which violates the declaration, the cheap test passed 79–94% of the time; the
baseline passed 2–5%. This is a variance-style declaration: useful when it is
defensible, never checkable in advance.

### 3c. To stop runs early, validly (`within_run/`, `multifidelity/`)

**The mechanism.** A run may report an interval [lo, hi] that surely contains
the statistic it would have produced, and stop. Every factor in the package is
non-decreasing in the sample (checked exactly), so each one-sided e-process
evaluated at the end of the interval least favourable to its null is
dominated by the e-process on the true values. Three consequences:

- The stopping rule for a run may be anything, even a rule that looks at the
  outer test's state.
- An interval that holds only with probability 1 − δ is valid after shifting
  the null by δ(b − a). An exact check gives a worst case of 0.99932 with the
  shift and 3.58 without it.
- This one mechanism covers both convergence certificates and threshold
  claims.

**Where it pays:**

| Case | Steps saved | Trusted beyond today |
|---|---|---|
| Ridge regression by gradient descent; certified distance to the end (gradient norm / strong convexity) | 110× (bounds), 89× (variance) | nothing |
| Linear regression, P(error ≤ 0.01 by step 200) ≥ 0.98, run stops at the hit (as sensitive as the baseline) | 6.8× healthy, 6.5× broken | nothing |
| Same at ≥ 0.8 (a weaker claim) | 80× healthy, 6× broken | nothing |
| Linear regression, hitting-time claim E[min(τ, 400)]/400 ≤ 0.5 | 148× healthy, 1.3× broken | nothing |
| Moons, accuracy ≥ 0.9 certified at a checkpoint from held-out points | 2.8× healthy, 1.6× broken | fresh evaluation points |
| Moons, the same in one pass over streaming data, scoring each fresh example before training on it (threshold claim) | 8.3× | one-pass training |

For claims about the mean, scoring fresh examples before training on them
saves only the evaluation cost (3.4%). It is invalid for multi-epoch or
full-batch training.

**Where it doesn't:**

- A claim about the *final* iterate of a neural network cannot be stopped
  early without trusting something.
- "Accuracy stays put after reaching the target" held on healthy moons runs
  but failed on broken ones, dropping by up to 0.12: the runs the test exists
  to catch.
- A 200-point held-out set needs the same number of runs as a 2000-point one
  under bounds (55.3 vs 55.0), so evaluation can shrink 10–20× for free.

## 4. Recommendations

In order of payoff for the canonical case. Items 1–5 keep every current
guarantee with no new trusted assumption; items 6–8 are opt-ins whose
trade-offs a user must accept knowingly.

1. **Seed-indexed replicates, consumed in order, with `workers=` / `batch=`
   and a planned first round.** This is the order-of-magnitude lever. Open
   design points: recovering from a crashed worker pool, cancelling replicates
   still running after the stop, and an opt-in flag because seeds map to
   different values. API sketch in `throughput/NOTES.md`.
2. **Run-level intervals.** Let a test function return or yield an interval
   for its final statistic and stop. This enables convergence certificates,
   threshold claims and hitting-time claims at no cost in validity. API sketch
   in `within_run/NOTES.md` (generator tests yielding per-step values) and
   `multifidelity/NOTES.md` (Design D).
3. **The Cantelli family** for tests that declare a variance: 1.4–1.6× fewer
   runs.
4. **Tests with several claims** that share replicates: 2–3× when a procedure
   is tested on several claims.
5. **Report the floor when the test is planned** ("a pass needs at least N
   runs if every run scores x"). Add a docs section on stating claims for
   expensive tests: catastrophe rate, tolerance, `miss_prob`, clipping in code
   and never only in `bounds`, and no averaging of runs.
6. **An opt-in "expensive" prior** that puts weight on the largest bet: up to
   15% fewer runs, at 7–21% more on cheap tests.
7. **A monitoring mode for CI** (`stack/`): a few runs per commit feed a
   cross-commit e-detector with bounds only. 11–44× fewer runs per commit on
   moons, in exchange for detection some commits after a bug lands instead
   of a per-commit pass certificate.
8. **Declarations about the rest of training** (a range after checkpoint
   *l*), presented as trusted, like `variance`. 7.5× on moons, and an explicit
   blind spot for late collapse.

Not recommended as built-ins:

- Control variates, multilevel Monte Carlo, Rhee–Glynn and learned proxies:
  valid, but ≤ 1.6× on realistic correlations, and below 1× under bounds only.
- Common-random-number regression tests with a profiled variance: the trust
  falls on broken code.
- Caching as a statistical feature.

## Caveats

- Timings come from a shared 4-core machine and drift by about 30% between
  runs. GPU vectorisation was not measured.
- The within-run and multilevel prototypes do not implement the fixed-*n*
  fallback at `n_max`. Tests that hit their cap are counted separately there.
- The multi-fidelity thread's declared ranges were set from the same bank of
  replicates its costs were measured on, so they are optimistic.
- The data files (`multifidelity/bank.npz`, `limits/pools.npz`,
  `variance_reduction/pools/`) are caches that the scripts regenerate.

All the threads' exact checks were rerun after the threads finished:
`limits/validity.py`, `within_run/exact_checks.py`,
`throughput/check_engine.py`, `multifidelity/check_factors.py` and
`variance_reduction/check_validity.py`. All passed, with worst-case expectations
at or below 1 up to floating-point error.
