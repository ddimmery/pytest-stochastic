# Limits: how few full replicates can a valid test use?

Thread question: what is the minimum number of full replicates (training
runs) any valid test can use, how close the current e-processes come to it,
and how much the claim, the statistic and the declarations move it.

Short answer. The current e-processes are already close to the floor: within
about 15% with `bounds` only, within about 2x with a declared `variance`.
No redesign of the evidence process can buy orders of magnitude. The large
factors (10x to 100x) come from the claim and the declarations, because the
floor is set by the worst law that the declarations and the BAD hypothesis
together allow. The best e-process change found (a Cantelli family for
declared variances) gives 1.4x to 2x where a variance is declared, at a cost
of about 5% on noisy variance-only tests.

All numbers below come from the scripts in this directory. Run them from the
repo root with `uv run python research/efficiency/limits/<script>.py`. The
outputs are saved next to them as `*.out`. Sample pools (`pools.npz`, 1000
full runs per problem and variant, 600 for MCMC) come from `pools.py`. The
harness `lib.decide` reproduces `SequentialTest` exactly (same hypotheses,
budgets and stopping rule) with a pluggable one-sided e-process; with the
framework's own `OneSidedEProcess` it matches `run_test` on the baseline
table (`floors.out` column `fw`: 44.0, 37.3, 4.1, 18.5, 141.9, ...).

## 1. Floors

### 1.1 Bounds only, every replicate at x

This generalises the footnote in `docs/guide/ml-training.md`. Take
declarations D (bounds `[a, b]`, optionally a variance or sub-Gaussian
parameter) and a hypothesis H that a verdict has to reject at level `ell`:

* a pass rejects each BAD region at `ell = miss_prob`;
* a fail rejects the OK half facing the data at `ell = failure_prob`.

Suppose the data are `x, x, ..., x`. If a law `Q` in H that satisfies D puts
mass `p` on `x`, then `Q` produces this data with probability `p^n`. So any
test that stops on it after n samples has `P_Q(stop) >= p^n`, which forces

    n >= ln(1/ell) / ln(1/p*),     p* = max { Q({x}) : Q in H, Q satisfies D }.

This is exact and non-asymptotic. It also holds for randomised tests that
stop with probability `1 - gamma`: replace `ln(1/ell)` by
`ln((1-gamma)/ell)`. The extremal Q is a two-point law, with mass `p` on `x`
and the rest on one point `z`, and its mean sits on the boundary `m` of H.
`p_star` in `lib.py` computes it.

| side / verdict | H | `p*` (bounds only) |
|---|---|---|
| greater, pass | mean <= m (m = BAD boundary) | (m - a)/(x - a) |
| less, pass | mean >= m | (b - m)/(b - x) |
| two-sided, pass | both regions, each at `miss_prob` | the larger n of the two |
| greater, fail | mean >= mu0 | (b - mu0)/(b - x) |
| less, fail | mean <= mu0 | (mu0 - a)/(x - a) |
| two-sided, fail | mean == mu0 | the one-sided row facing x |

Another way to read this: write `r = 1 - p* = (x - m)/(x - worst)`, where
"worst" is the end of the range behind the hypothesis. Then

    n >= ln(1/ell) / -ln(1 - r)  ~  ln(1/ell) / r,

which is the classical zero-failure demonstration count. With bounds alone,
a pass has to rule out the procedure that scores `x` most of the time and
collapses to the worst value on a fraction `r` of seeds. Ruling out a
catastrophe rate `r` at level beta takes about `ln(1/beta)/r` clean runs,
whatever the test (`claims.out` A: r = 0.05 needs 90 runs at beta = 0.01,
r = 0.3 needs 13, r = 0.7 needs 4).

Data that are not all equal: for a law P (healthy runs) the corresponding
statement is the expected-sample-size bound
`E_P[tau] >= kl(1-gamma, beta) / KL_inf(P, H)` (Kaufmann, Cappé & Garivier
2016, Lemma 1), where `kl` is the binary relative entropy and
`KL_inf(P, H) = max_{0<=lam<=1/(m-a)} E_P ln(1 + lam (X - m))` (Honda &
Takemura 2010). That is the growth rate of the best constant bet. On the
empirical law, `n KL_inf(P_n)` is the log-wealth of the best constant bet in
hindsight. For all three problems the spread of the runs is small compared
with their distance to the worst value, so this "info" floor is within a few
percent of the point-mass floor (`floors.out`).

### 1.2 Declared variance / sub-Gaussian parameter

With `Var <= sigma^2` (trusted, not checked), the two-point law must also
satisfy `p d^2/(1-p) <= sigma^2`, where `d = |x - m|`. That is Cantelli's
inequality:

    p* = min( sigma^2 / (sigma^2 + d^2),  bounds p* )
    n  >= ln(1/ell) / ln(1 + d^2/sigma^2)

Both terms are exact. The minimum over moment-constrained laws of the KL
divergence (`kl_inf_variance`, computed by convex duality) reproduces
`-ln p*` for point masses to within 1e-5 (`rates.out`). With a sub-Gaussian parameter the largest p for which the
two-point law is sigma-sub-Gaussian (the Kearns-Saul optimal proxy) gives a
valid floor. The sub-Gaussian e-process achieves `exp(d^2/2 sigma^2)` per
sample, so the true floor lies between `ln(1/beta)/ln(1/p_KS)` and
`2 sigma^2 ln(1/beta)/d^2`. These coincide for `d/sigma >= 2` and differ by
up to 2x below that (`claims.out` A).

One replicate can suffice only if `ln(1/p*) >= ln(1/beta)`. At
beta = 0.01 that means `d/sigma >= 9.95` with a variance, `d/sigma >~ 3.0`
with a sub-Gaussian parameter, and with bounds alone that the BAD boundary
lies within 1% of the range from the bad end (`m - a <= 0.01 (x - a)`).

### 1.3 Floors against the framework (`floors.py` -> `floors.out`)

Variance declared as `(2 sd)^2` with sd from 40 healthy runs, as in the
baseline; sub-Gaussian parameter `2 sd`. "pt" is the point-mass floor at the
pool mean, "info" is `ln(1/ell)/KL_inf` for the empirical law of the pool,
"fw@x" is the framework on constant data, and "fw" is the framework on
bootstrap sequences (mean of 100).

| problem | decl | healthy: pt / info / fw | broken: pt / info / fw |
|---|---|---|---|
| moons_mlp | bounds | 39 / 38.2 / 44.0 | 34 / 34.2 / 37.3 |
| moons_mlp | var | 2 / 1.8 / 4.1 | 10 / 10.6 / 18.5 |
| moons_mlp | subG | 1 / - / 1.6 | 7 / - / 8.1 |
| linreg_sgd | bounds | 124 / 123.6 / 141.9 | 18 / 17.6 / 19.4 |
| linreg_sgd | var | 1 / 0.8 / 2.0 | 4 / 3.3 / 5.3 |
| metropolis_mean | bounds | 68 / 67.4 / 78.7 | 157 / 156.5 / 174.6 |
| metropolis_mean | var | 3 / 2.5 / 6.2 | 7 / 6.1 / 10.3 |
| metropolis_mean | subG | 2 / - / 3.3 | 2 / - / 2.8 |

Where the framework loses, by construction:

* Bounds, pass: half the betting prior sits on the cap bet `1/(m-a)`, and
  on concentrated data the cap is the optimal bet, so the framework pays
  `ln 2` nats. At 0.12 nats per run for moons that is 6 runs; for linreg
  (0.037 nats per run) it is 19.
* Bounds, fail: `failure_prob` is split in half with the fixed-n stage, and
  a two-sided OK hypothesis averages two e-processes. Each costs `ln 2`, out
  of about 19 nats, so 3.5% each.
* Variance: Catoni's influence function grows only logarithmically. For
  `d/sigma` between 3 and 30 its best single bet earns 0.6 to 1 nat per
  sample less than the floor's `ln(1 + d^2/sigma^2)`. The framework's mixture (5 bets, geometric
  weights, and family weight 1/2 next to the betting family) earns about
  60% of the floor (`rates.out`: at d/sigma = 3.4 the floor is 2.53 nats
  per sample, the best Catoni bet 1.88, the framework's mixture 1.48).

### 1.4 Tighter bounds for linreg_sgd

The distance statistic lives near 0.0035 in a declared range `[0, 1]`, with
BAD at mean >= 0.04. So `r = (0.04 - 0.0035)/(1 - 0.0035) = 0.037` and the
floor is 124 runs. The framework uses 142.

Declaring `bounds=(0, 0.1)` without clipping is not valid. The run-time
check only catches a violation if one is drawn before the test stops. Take
the BAD law that diverges (distance 1.0) on a fraction r of seeds and is
healthy otherwise. It passes with probability at least
`(1-r)^tau * P_healthy(pass by tau)`. That stays below `miss_prob` only if
`tau` reaches the floor computed with the *true* range, which is the same
floor again. Measured with the real `run_test` (`tight_bounds.py`, 2000
seeds): with r = 0.037 (mean 0.040) the false-pass rate is 0.651 against
`miss_prob = 0.01`; with r = 0.2 (mean 0.20) it is still 0.074. With the
honest `bounds=(0, 1)` it is 0.005 and 0.000.

Clipping is valid, and it changes the claim. Return `min(dist, c)` and
declare `bounds=(0, c)`: the bounds then hold by construction, so they are
checked, and the test certifies `E[min(X, c)] < m`. Since
`E[X] = E[min(X, c)] + E[(X - c)_+]`, a pass says nothing about rare
excursions above c. The smallest catastrophe rate a pass still rules out
is `r = (m - x)/(c - x)`. From `claims.out` C (floor pass/fail; framework and
GRAPA means, healthy pass / broken fail):

| statistic | floor | framework | GRAPA | catastrophe rate ruled out |
|---|---|---|---|---|
| min(dist, 1), bounds (0, 1) | 124 / 18 | 141.9 / 19.4 | 124.1 / 18.8 | 0.037 |
| min(dist, 0.5) | 61 / 18 | 69.5 / 19.4 | 61.0 / 18.8 | 0.073 |
| min(dist, 0.2) | 23 / 18 | 26.0 / 19.4 | 23.0 / 18.8 | 0.19 |
| min(dist, 0.1) | 10 / 18 | 11.1 / 19.4 | 10.0 / 18.8 | 0.38 |
| min(dist, 0.05) | 3 / 21 | 4.0 / 22.2 | 3.4 / 21.7 | 0.79 |

Clipping at 0.1 cuts the passing test from 142 to 11 runs (13x). Clipping
at 0.05 cuts it to 4 runs (35x). The broken variant (mean 0.057) is still
caught every time. Clipping is legitimate when the claim you care about is
"the clipped error is small on average": runs beyond c count as c, and you
accept that a bug hitting fewer than a fraction r of seeds can pass. If
rare divergence must be caught, nothing does it in fewer than about
`ln(1/beta)/r` runs.

## 2. E-processes for very small n

The candidates keep the framework's hypotheses, budgets and stopping rule.
`lib.Design` builds mixtures of the families below with fixed family
weights.

| name | what changes |
|---|---|
| cap-only / cap-0.9 | betting grid as now, but with 100% / 90% of the prior on the cap bet |
| plug-in | predictable aGRAPA bet `min(cap, m_hat/(v_hat + m_hat^2))` with an optimistic prior (one pseudo-observation at the design gap, no spread) |
| grapa | predictable empirical-Kelly bet: `argmax_{0<=lam<=cap}` of the past log-wealth plus a pseudo-observation at the design gap |
| grapa-mix | 0.9 grapa + 0.1 framework grid |
| fw+cantelli | the framework plus a Cantelli family at equal family weight, factor `((y + u)_+)^2 / (sigma^2 + u^2)` with `u = sigma^2/gap` |
| expensive | 0.8 Cantelli (or 0.8 sub-Gaussian), 0.1 Catoni, 0.1 bounds (0.9 grapa + 0.1 grid) |

### 2.1 Validity

What each design assumes:

* GRAPA, plug-in and cap-heavy rely only on `bounds`, which are checked at
  run time. Any predictable `lam_t` in `[0, 1/(m - a)]` makes
  `prod (1 + lam_t y_t)` a non-negative supermartingale under
  `E[y_t | past] <= 0`. That is Waudby-Smith & Ramdas (2024), and the
  argument needs no mixture.
* Cantelli relies on `variance`, which is trusted, exactly as the Catoni
  family does now. Proof: let `mu = E y <= 0`. Since `(.)_+^2` is
  non-decreasing, `E[(y + u)_+^2] <= E[(y - mu + u)_+^2] <= E[(y - mu + u)^2]
  = Var + u^2 <= sigma^2 + u^2`. The factor is sharp: on point-mass data it
  earns `ln(1 + d^2/sigma^2)` per sample when `u = sigma^2/d`, which is
  exactly the floor of 1.2, and it is insensitive to u (2.47 against 2.53
  nats at u = sigma^2/(d/2), `rates.out`). Its one weakness is that it is
  zero for `y <= -u`, so it must sit in a mixture with a family that never
  goes bankrupt (Catoni or betting).
* A fixed mixture of such processes is again a test supermartingale.

Evidence (`validity.py` -> `validity.out`):

1. The exact one-step expectation `E[exp g]` of the full `expensive`,
   `grapa` and `fw+cantelli` mixtures, over 400 random discrete laws that
   satisfy bounds, variance and, sometimes, a sub-Gaussian parameter, never
   exceeds 0.99999998.
2. A linear program over all laws on an 8001-point grid with mean <= 0 and
   variance <= sigma^2 puts the worst case of the Cantelli factor at
   1.000000000 (it is tight), for 8 (sigma, gap) pairs.
3. Enumerating every length-5 path under 30 three-point laws with mean on
   the null boundary gives a maximum `E[E_5]` for GRAPA of 1.000000000000:
   a martingale, as it should be.
4. End-to-end at `miss_prob = failure_prob = 0.1`, 2000 seeds per cell, the
   moons claim, under the extremal two-point laws of 1.1 and 1.2 (BAD laws
   built for x = 0.9, 0.948 and 0.99, OK laws for x = 0.8, 0.85 and 0.87).
   The largest false-pass rate is 0.0525 (expensive, bounds), and the largest
   false-fail rate is 0.0475, against a sequential false-fail budget of
   0.05. Every rate is within budget.

### 2.2 Replicates on the shared problems (`designs.py` -> `designs.out`, 100 seeds)

| problem | decl | variant | floor | framework | cap-0.9 | grapa | fw+cantelli | expensive |
|---|---|---|--:|--:|--:|--:|--:|--:|
| moons | bounds | healthy | 39 | 44.0 | 39.6 | 38.8 | 44.0 | 39.2 |
| moons | bounds | broken | 34 | 37.3 | 36.1 | 35.9 | 37.3 | 36.0 |
| moons | var | healthy | 2 | 4.1 | 4.1 | 4.1 | 3.0 | 2.4 |
| moons | var | broken | 10 | 18.5 | 18.5 | 18.5 | 12.2 | 11.7 |
| linreg | bounds | healthy | 124 | 141.9 | 126.8 | 124.1 | 141.9 | 125.4 |
| linreg | bounds | broken | 18 | 19.4 | 18.9 | 18.8 | 19.4 | 18.8 |
| linreg | var | healthy | 1 | 2.0 | 2.0 | 2.0 | 1.4 | 1.0 |
| linreg | var | broken | 4 | 5.3 | 5.3 | 5.3 | 4.0 | 4.0 |
| mcmc | bounds | healthy | 68 | 78.7 | 70.4 | 69.0 | 78.7 | 69.7 |
| mcmc | bounds | broken | 157 | 174.6 | 169.5 | 168.6 | 174.6 | 169.1 |
| mcmc | var | healthy | 3 | 6.2 | 6.2 | 6.2 | 4.0 | 3.3 |
| mcmc | var | broken | 7 | 10.3 | 10.3 | 10.3 | 7.5 | 7.0 |

Procedure steps and wall time scale with replicates (cost per run is 348,
800 and 8000 steps). With a variance declared, `expensive` uses 1.7x to 2x
fewer runs on passing tests (moons 4.1 to 2.4, linreg 2.0 to 1.0, mcmc 6.2
to 3.3) and 1.3x to 1.6x fewer on failing ones, which is essentially the
floor. With bounds only, the best gain is 1.13x to 1.14x, again to the
floor. Every verdict was correct. The sub-Gaussian rows (in `designs.out`)
move from 1.6 to 1.4 and from 3.3 to 3.0, against floors of 1 and 2.

### 2.3 What the gains cost elsewhere (`robustness.py` -> `robustness.out`)

These are the scenarios of `benchmarks/sample_counts.py`, run at the
default `miss_prob = 1e-3`, plus failing versions (mean at
`expected - 2.5 tol`) and a "2% of runs crash to 0" scenario.

* Negative result: grapa on its own is unsafe. With the optimistic prior,
  its first bet is the cap. A sample at the very edge of the range (a
  Bernoulli 0, a crashed run scoring 0) bankrupts it for good. It then
  never passes and runs to `n_max`: Bernoulli(0.5) took 3702 samples
  against 574, Bernoulli(0.96) 3989 against 123, the crash scenario 560
  against 112. A betting process that has to survive edge values needs
  never-bankrupt mass, and grapa-mix keeps 10% on the framework grid.
* The cap-heavy designs (cap-0.9, grapa-mix, expensive) trade evenly. They
  save 8% to 9% on concentrated data (low-noise 35.6 to 32.5, training
  accuracy 63.2 to 58.1, OLS 177 to 163) and lose 7% to 21% on
  high-variance bounded data (Uniform 193 to 208, Bernoulli(0.5) 574 to
  697, Bernoulli(0.96) 123 to 148). The framework's 50/50 prior is a
  sensible default, and the cap-heavy prior is only worth it for tests
  known to be expensive and well behaved.
* fw+cantelli is identical to the framework when no variance is declared.
  With a variance it gains (training accuracy with `variance=0.05^2`: 7.9 to
  5.2 to pass, 27.9 to 18.1 to fail; OLS with bounds and variance: 22.1 to
  20.1 and 33.5 to 26.0) and costs at most 5% (N(0,1) and t3 with variance
  only: 521 to 548, 481 to 508). `expensive` costs 22% there (633). This is
  the one change that pays as a default.

### 2.4 Budget split (`splits.py` -> `splits.out`)

Giving the sequential stage 99% of `failure_prob` instead of 50% saves 3%
on failing tests (moons 37.3 to 36.0, mcmc 174.6 to 168.7, linreg 19.4 to
18.8). It costs `n_max` about 25% more, which matters only for tests that
reach the cap. A signed predictable bet for two-sided OK hypotheses would
remove the remaining `ln 2` (about 3.5% on mcmc). The pass budget is
already almost all sequential (`beta_seq = miss_prob - 5e-9`).

Not pursued: a hybrid factor that uses bounds and variance together
(`1 + lam y + eta((y+u)_+^2 - sigma^2 - u^2)`). On concentrated data the
floor `min(p_var, p_bounds)` is already reached by the better of the two
pure factors, so a hybrid can only help in the noisy, many-sample regime
this thread is not about.

## 3. Claim design for expensive tests

Every rule below follows from `n ~ ln(1/beta) / ln(1/p*)`. The numbers come
from `claims.out` unless marked otherwise.

1. **Decide which catastrophe rate you need to catch, and size the claim to
   it.** With bounds only, a pass costs about `ln(1/beta)/r` runs, where
   `r = (healthy - BAD boundary)/(healthy - worst value)`. Catching
   1-in-25 collapses (r = 0.04) at beta = 0.01 takes about 113 runs. Catching
   a bug that breaks most seeds (r = 0.7) takes 4. This is the single
   biggest lever, and it is a property of the claim, not of the test.
2. **Leave room, and widen the tolerance.** Moons at miss_prob = 0.01:
   expected 0.92 / atol 0.02 needs 62 runs, 0.90/0.03 needs 39, 0.85/0.05
   needs 20, 0.80/0.10 needs 11, 0.70/0.10 needs 8 (table B).
3. **Raise `miss_prob`.** The count scales with `ln(1/miss_prob)`, so
   1e-3 to 1e-2 to 0.1 gives 58 to 39 to 20 for moons. Leave
   `failure_prob` alone: it only costs failing runs.
4. **Put the BAD boundary near the worst end of the range.** Clip the
   statistic (with `bounds` equal to the clip) so that BAD sits a sizeable
   fraction of the way from healthy to the worst value. linreg clipped at
   0.1 needs 11 runs instead of 142; the MCMC estimate clipped to `[0, 1]`
   needs 6.6 instead of 78.7 (`[-0.5, 1.5]`: 15.9; `[-1, 2]`: 25.0). Clip in
   the test code. Declaring bounds you don't enforce is invalid (1.4).
   Clipping changes the claim to the clipped mean.
5. **Tighten both ends.** The pass floor depends on the bound behind BAD
   and the fail floor on the bound behind OK. A transform that helps one can
   hurt the other: `log10(dist)` on `[-6, 0]` passes in 11 runs but needs
   115 to fail the broken variant, against 19 on the raw scale, because the
   log also compresses the broken values towards OK.
6. **Indicators are the extreme of clipping.** "Converged" indicators
   behave like reliability demonstrations: P(dist > 0.03) <= 0.3 +- 0.2
   passes in 4 to 5 runs and fails the broken variant in 16 to 17. P(acc >
   0.87) >= 0.5 - 0.2 passes in 3 runs. The claim is much weaker, though: it
   ignores how far off a run is, and it misses a procedure that converges
   but to a slightly wrong answer unless the threshold is placed carefully.
7. **Never average runs into one sample.** Averaging k runs leaves the mean
   and range unchanged, so the bounds floor in runs is multiplied by k (39,
   78, 156 runs for k = 1, 2, 4). With a variance the floor in runs is
   `k ln(1/beta)/ln(1 + k d^2/sigma^2)`, which grows with k (2, 4, 8 runs)
   (table D). Averaging *within* a run (a larger evaluation set) only helps
   through a smaller declared variance.
8. **Declare what you can defend.** A variance moves the floor from 39 runs
   to 2 for moons and from 124 to 1 for linreg (the `expensive` design uses
   2.4 and 1.0). A sub-Gaussian parameter allows a
   single run when `d/sigma >= 3`. Both are trusted, not checked, so the
   speed comes entirely from the assumption, and the assumption is "no rare
   catastrophes" (Cantelli caps the BAD law's catastrophe mass at
   `sigma^2/(sigma^2 + d^2)`).

## 4. API sketch

* Add the Cantelli family to `OneSidedEProcess` whenever a second-moment
  bound is declared, at equal family weight with `u = sigma^2/gap`. No API
  change. Add `E[exp g] <= 1` checks to `tests/test_sequential.py` (the
  random-law and LP checks above) and a calibration case.
* Add an opt-in `@stochastic_test(..., samples="expensive")`, or let
  `--stochastic-tune` set it after timing the test and record it in
  `.stochastic.toml`, so that it is fixed before the run and stays valid.
  It reweights to grapa-mix and 0.8 Cantelli / sub-Gaussian. The gain is 1.1x
  to 1.2x, so it is optional.
* Report the floor at plan time: "with these declarations a pass needs at
  least N runs if every run scores x, and rules out catastrophe rates
  >= r". This could be `plan.min_replicates(x)`, computed by `p_star` and
  `floor_n`. It is generic (no ML library involved) and tells users before
  any training run whether the claim is affordable.
* A `clip=(lo, hi)` argument that clips the return value and sets
  `bounds`, so the change of claim is explicit in the test and in the
  report ("certifies E[clip(X)] ...").

## Limitations

* The floors are for the framework's hypotheses (edge-adjusted
  `bad_regions` / `ok_nulls`). For the stated hypotheses they are the same
  here except where the edge adjustment moved a boundary.
* The sub-Gaussian floor is only a bracket (1.2).
* The bootstrap pools stand in for fresh runs: they get efficiency right,
  but they are not used for any validity claim.
* The broken moons variant has sd 0.033, above the declared `(2 sd)^2`
  bound of 0.032. This does not affect fail validity, which concerns OK laws
  only.
