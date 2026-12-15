# Multi-fidelity: replacing full runs by truncated ones

Thread question: a replicate produces checkpoint metrics on the way to its
final value for free. Can cheap truncated replicates stand in for most full
ones, validly, and cut the cost of a test by orders of magnitude?

## Short answer

- **Not with checked assumptions alone.** If you declare only what the
  framework already checks (bounds of the metric), no design that uses
  truncated runs can need fewer full runs than the bounds-only floor
  `ln(1/miss_prob) / ln((x - a)/(m - a))`. The reason is a late failure
  that truncated runs can't see (theorem below). Measured, the multilevel
  test with bounds-only corrections costs 1.25–2.5× *more* than the
  baseline on healthy runs, and does not decide broken ones within
  200 full-run equivalents.
- **Not through variance reduction on these problems.** At the cheap
  checkpoints the metric hardly predicts the final value (correlation ≤ 0.1
  at 3–5% of the cost). The best oracle multilevel, control-variate,
  learned-proxy or Rhee–Glynn estimator saves at most 1.4× (moons, learned
  proxy) and nothing on linreg and MCMC.
- **Yes, about 6–8×, if you trust a statement about the rest of training.**
  An example is "accuracy at step 300 is at least accuracy at step 10, and
  at most 0.25 above it". Healthy moons drops from 15,100 to 2,000 steps,
  and healthy linreg from 113,000 to 17,400. Every full run checks the
  statement, but the runs that stop early can't, so it is *trusted*. With
  only 2–3 full runs, a late failure on 11% of seeds gets through about
  80% of the time (bounds-only baseline: 2%).
  Against the baseline with a declared variance, which is equally trusted,
  the gain is 0.5–2.3×.
- **Yes, about 100×, when the procedure can certify its own remaining
  change.** An iterative solver can often bound how far it still is from
  where it will end, for example through a gradient norm with strong
  convexity. Truncated runs then give a sure interval for the final value,
  and nothing needs to be trusted. Ridge regression by gradient descent with
  a generous step budget drops from 190,000 to 1,800 steps. Neural-network
  training has no such certificate.

The rest of this file gives the evidence for each point.

## Setting

Levels: checkpoint `l_0 < ... < l_K = L`. A replicate truncated at `l` costs
`C_l` (steps + evaluations; `bank.py: level_costs`). Because a truncated run
is a prefix of the full one (`problems.py`), a run to `l_k` yields
`f_{l_k}` and every earlier checkpoint. `E f_L = E f_{l_0} + sum_k E(f_{l_k} -
f_{l_{k-1}})`.

All simulations resample a bank of 1,500 full replicates per problem and
variant (`bank.py`). The bank's empirical distribution is treated as the truth.
This is exact for the error-rate checks and approximate for the costs. On the
bank, the baseline reproduces BRIEF.md's live numbers: 43.5 vs 43.9 runs,
141.8 vs 141.8, 78.4 vs 78.8.

What the levels look like (`variance_budget.out`, `explore.py`):

| problem | cheapest useful level | C_l/C_L | corr(f_l, f_L) | sd(f_L − f_l) / sd(f_L) | observed range of f_L − f_l (healthy) |
|---|---|--:|--:|--:|---|
| moons | step 10 | 0.05 | −0.07 | 1.5 | [0.026, 0.207] |
| moons | step 150 | 0.55 | 0.85 | 0.53 | [0.011, 0.069] |
| linreg | step 100 | 0.125 | 0.04 | 5.2 | [−0.047, −0.005] |
| linreg | step 200 | 0.25 | 0.01 | 1.5 | [−0.006, 0.005] |
| MCMC | step 4000 | 0.5 | 0.62 | 1.1 | [−0.22, 0.24] |

The corrections have *more* spread than the final metric everywhere except
late moons checkpoints. That rules out classical MLMC gains. What the cheap
levels do offer is *one-sided structure*: moons accuracy never fell after
step 10 in 1,500 runs, and linreg error never rose after step 100.

## Result 0: late failures set a floor on full runs (theorem)

*Claim.* Take any test procedure that may run each replicate to any horizon,
choose horizons adaptively, and use any information produced before step
`L`. Suppose it guarantees P(pass) ≤ β for every distribution of replicates
whose mean is in BAD and which meets the declarations. Let it pass a
distribution `P0` (mean `μ0`) with probability `1 − ε`. Then

    E_P0[ N_L | pass ] ≥ ln((1 − ε)/β) / (−ln(1 − q*)),

where `N_L` is the number of replicates run to completion, `q*` is the
smallest probability of a late collapse that moves the mean into BAD, and
the collapse must be allowed by the declarations. With bounds `[a, b]`
only, the collapse sets `f_L = a` after the last truncation point, so
`q* = (μ0 − m)/(μ0 − a)` and the bound is `ln(1/β)/ln((μ0 − a)/(m − a))`.
That is exactly the footnote floor in `docs/guide/ml-training.md`: 38 runs
for moons, 123 for linreg and 67 for MCMC.

*Proof.* Let `P_q` be `P0` with each replicate independently collapsing
with probability `q` after the last checkpoint any truncated replicate
observes. Every truncated observation has the same law under both. On the
event that no collapse was observed, the likelihood ratio is
`(1 − q)^{N_L}`. So `β ≥ P_{q*}(pass) ≥ E_0[1{pass} (1 − q*)^{N_L}]`, and
Jensen's inequality finishes the proof. ∎

Consequences:

1. Under bounds alone, truncated runs cannot reduce the number of *full* runs
   below the baseline's floor, however cheap and informative they are. The
   baseline is already close to the floor (moons 44 vs 38), so there is
   nothing left to gain.
2. Every design below that beats the floor does so through a declaration
   that excludes deep late collapses. Such a declaration is checkable only
   on full runs.
3. A declaration on the correction, `f_L − f_l ≥ c_lo`, changes the
   adversary to "drop by `|c_lo|` late". The floor then becomes
   `ln(1/β)/(−ln(1 − q*))` with `q* = (μ0 − m)/(E[f_L − f_l] − c_lo)`. It is
   zero when `E f_l + c_lo > m`.
4. Detecting violations has its own cost. A late failure that violates the
   declaration on a fraction `q` of seeds escapes with probability
   `(1 − q)^{N_L}`. Escaping with probability at most β for every failure
   that can reach BAD takes `N_L ≥ ln(1/β)/(−ln(1 − q*))` full runs, which
   is the floor again. *Full protection against arbitrary late failures
   costs exactly the floor.*

## Result 1: the variance ceiling (oracle, assumption-free)

`variance_budget.py`, output in `variance_budget.out`. The table shows
cost × variance for the best estimator of each kind relative to plain MC on
full runs, with oracle allocations. A value below 1 is a gain.

| | moons healthy | moons broken | linreg healthy | linreg broken | MCMC healthy | MCMC broken |
|---|--:|--:|--:|--:|--:|--:|
| best two-level MLMC | 1.31 | 6.96 | 4.07 | 4.04 | 4.35 | 4.31 |
| best multilevel (any subset) | 1.31 | 6.96 | 4.07 | 4.04 | 4.35 | 4.31 |
| control variate f_l + extra truncated runs | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| learned proxy (PPI, ridge on checkpoints + loss curve) | **0.71** (step 10, R² = 0.51) | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |
| Rhee–Glynn single-term | 7.2 | 98 | 27,000 | 753 | 45 | 54 |
| Rhee–Glynn coupled-sum, optimal N | 1.00 (all mass on L) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Wherever a test is variance-limited, multi-fidelity is worth at most 1.4×
here. MLMC needs `Var(f_l − f_{l−1})` to fall faster than `C_l` grows.
Training and MCMC runs do the opposite: the final value depends on noise
injected late, through the SGD iterate and the chain tail. Only the
learned proxy gains anything. It finds that the *early loss curve* predicts
moons' final accuracy (R² = 0.51 at step 10) even though the early accuracy
doesn't.

## Design A: multilevel sequential test (split-infimum e-process)

Code: `mf.py`. Each replicate is assigned to one level *before* it runs:
level 0 returns `f_{l_0}`, and level k returns the correction
`f_{l_k} − f_{l_{k−1}}` of a run to `l_k`. Per-level evidence comes from the
existing one-sided e-processes: betting under bounds, Catoni under a
variance.

**Validity.** To reject `H: Σ_k μ_k ≤ m`, cover the null values of levels
`0..K−2` by grid cells of width `h`. In each cell, evaluate level `k < K−1`
at the cell's upper end `v_k` and the last level at `m − Σ (lower ends)`. If
the truth satisfies `Σ μ ≤ m`, then in its cell `μ_k ≤ v_k` for *every*
level. The evaluated product is then a product of test supermartingales
under the truth: each sample multiplies only its own level's factor, and
the allocation is predictable. `E_t = min over cells of Π_k E_k(v_k)` lies
below that product, so Ville's inequality gives `P(sup E_t ≥ 1/β) ≤ β`.
The argument needs no union bound across levels and no monotonicity in the
null. The grid costs a slack of at most `(K−1)h` in the null (`h = tol/10`).
Pass, fail and the tolerance rule are the same as in `SequentialTest`, with
the multilevel estimate `Σ_k mean_k`. With three or more levels, the
infimum compounds the losses of near-null bets. A "no bet" component with
weight 0.25 bounds those losses; without it the three-level test never
decided.

**Checks.** `check_factors.py` verifies three things.

1. The vectorised grid reproduces `OneSidedEProcess` exactly.
2. Every component has `E[exp g] ≤ 1` (max 1.000000000000) at mean = null.
   This is an exact sum over random discrete distributions on the declared
   range, with the declared variance where there is one.
3. On random paths, the split-infimum never exceeds the product at the
   truth's cell.

`sim_errors.py` checks end-to-end error rates at budgets of 0.1 (results
below).

**What is checked, what is trusted.**

| declaration | where it enters | status |
|---|---|---|
| bounds of f | level 0, every replicate | checked on every replicate |
| range of the correction `f_L − f_l` ("remaining change") | last level | checked on every *full* run; trusted for the truncated ones, which never reach L |
| variance of f_l, of the correction | Catoni components | trusted (as `variance` today) |
| coupling: a truncated run is a prefix of the full one | unbiasedness of the telescoping sum | structural, guaranteed if the framework truncates the same run (see API) |

**Cost** (`sim_levels.py --trials 40`, `sim_levels.txt`). Costs are in
procedure steps, with replicates listed as coarse/full. The "× bounds" and
"× var" columns divide the bounds-only and declared-variance baselines by
the design's cost.

| problem | design | healthy cost (coarse/full) | × bounds | × var | broken: cost, outcome |
|---|---|--:|--:|--:|---|
| moons | baseline, bounds | 15,147 (43.5 runs) | 1 | | 13,241, fail |
| moons | baseline, var (2 sd)² | 1,418 (4.1) | | 1 | 6,716, fail |
| moons | step 10, bounds-only correction | 19,435 (57/53) | 0.78 | | 69,723, 100% undecided |
| moons | step 10, correction in [0, 0.25] | 2,032 (54/3.0) | **7.5** | 0.70 | 672, 100% violation |
| moons | step 40, correction in [0, 0.15] | 3,950 (45/3.0) | 3.8 | | 1,145, 97% violation |
| moons | step 150, correction in [−0.1, 0.6] (holds for broken too) | 11,288 (46/7.5) | 1.3 | | 69,357, 88% undecided |
| moons | step 40, [0, 0.15] + variances | 623 (4.3/1.0) | **24** | **2.3** | 761, 75% violation / 25% fail |
| moons | 3 levels, steps 10, 40 | 2,177 (63/3.9/2.3) | 7.0 | | 593, violation |
| linreg | baseline, bounds | 113,400 (141.8) | 1 | | 15,620, fail |
| linreg | baseline, var | 1,600 (2.0) | | 1 | 4,400, fail |
| linreg | step 100, bounds-only correction | 141,500 | 0.80 | | 160,330, undecided |
| linreg | step 100, correction in [−0.1, 0] | 17,378 (149/3.1) | **6.5** | | 28,748, 82% fail / 17% violation |
| linreg | step 200, correction in [−0.05, 0.05] (holds for broken) | 36,265 | 3.1 | | 22,195, fail |
| linreg | step 200, [−0.01, 0.01] + variances | 1,200 (2.0/1.0) | 95 | **1.3** | 1,615, 62% fail / 38% violation |
| MCMC | baseline, bounds | 627,400 (78.4) | 1 | | 1,396,000, fail |
| MCMC | baseline, var | 51,200 (6.4) | | 1 | 86,800, fail |
| MCMC | step 2000, bounds-only correction | 1,600,800, 88% undecided | 0.39 | | undecided |
| MCMC | step 2000, correction in [−0.5, 0.5] | 295,750 (103/11) | 2.1 | | 508,050, fail |
| MCMC | step 4000, [−0.3, 0.3] + variances | 114,100 (13/7.7) | 5.5 | **0.45** | 111,600, fail |

How to read it:

- With a bounds-only correction (range `[a−b, b−a]`), every problem gets
  *worse*. This is the theorem: the correction level hits the same floor
  on full runs, and the coarse runs come on top.
- With a declared one-sided remaining-change range, healthy runs need about
  3 full runs. The coarse level then dominates the cost, and its own
  bounds-only floor is *worse* than the final level's because `f_l` sits
  closer to the threshold. That gives 6.5–7.5× at the cheapest checkpoint,
  where `C_L/C_l ≈ 8–19`. The gain can't exceed `C_L/C_l` times (baseline
  floor / coarse floor).
- Variance declarations on both levels cut moons and linreg to about one
  full run plus a few truncated ones. That is 1.3–2.3× better than the
  equally trusted var baseline, and worse for MCMC, whose correction is
  noisier than the final value.
- Broken variants mostly end in a *violation*: a broken run improves by
  more than the healthy profile allows, and the test errors after 1–2 full
  runs. A violation is not a pass, so it costs nothing in miss_prob. It
  would be a false alarm if the declaration were wrong for a healthy
  procedure, which is the same risk as with today's `bounds`. When the
  declaration also covers the broken behaviour (moons
  `[−0.1, 0.6]`, linreg `[−0.05, 0.05]`), failing is *slower* than the
  baseline. To fail, the test needs an upper bound on the correction, and
  that bound is wide.
- Allocation (`alloc_compare.txt`): greedy evidence-per-cost (2,061 steps)
  beats MLMC `n_k ∝ sqrt(V_k/C_k)` (2,924). Variance isn't what limits
  evidence here; range is. Forcing at least 10 full runs, to catch late
  failures that hit 37% of seeds w.p. 99%, raises the cost to 4,252, and at
  least 21 full runs (20% of seeds) raises it to 8,307.

Bookkeeping costs 1.7–3.2 ms per replicate with two levels and 22 ms with
three (`overhead.txt`). That is negligible next to a real training run, but
comparable to one toy moons run (16 ms), so wall time on *these* problems
tracks steps only roughly.

## Design B: Rhee–Glynn randomized truncation

Each replicate draws a horizon `N` and returns
`Z = Σ_{k≤N} D_k / P(N ≥ k)`, where `D_0 = f_{l_0}` and
`D_k = f_{l_k} − f_{l_{k−1}}`. Its expectation is exactly `E f_L`, since
the level count is finite. It is an ordinary i.i.d. sample and plugs into
`run_test` unchanged (`sim_randomized.py`).

- Range: `[a − (b−a) Σ_k 1/P(N ≥ k), b + ...]`, so bounds-only betting is
  throttled by the smallest `P(N ≥ k)`. On moons this takes 44,000
  replicates and 880,000 steps, against 15,100 for the baseline.
- Variance: `Σ_k E[D_k²]/P(N ≥ k) − μ²`, which needs `E D_k²` to decay
  faster than `C_k` grows. Here it doesn't. sd(Z) is 1.15 for moons, 0.54
  for linreg and 1.08 for MCMC, against sd(f_L) of 0.016, 0.001 and 0.068.
  With a declared variance the cost is 120,000, 507,000 and 577,000 steps:
  10 to 300 times the var baseline. The optimal horizon distribution puts
  all its mass on L, which is plain MC.
- Negative result: Rhee–Glynn is the right tool when corrections shrink
  geometrically, as for SDE discretisation or a contracting solver. It is
  the wrong tool for training runs, whose last steps still inject O(1)
  noise.

## Design C: learned proxy (prediction-powered, randomized)

Every replicate runs to `l`. Independently of what it shows, it continues to
L with probability π. It returns `Z = g(T_l) + (ξ/π)(f_L − g(T_l))`, where
`g` is a ridge prediction of `f_L − f_l` from the checkpoint metrics and
loss-curve features seen by step `l`. `g` is refitted on the replicates
*before* this one that ran to completion, and clipped to
`[f_l + c_lo, f_l + c_hi]`.

**Validity does not depend on g.** `E[Z | past] = E f_L` because `ξ` is
independent of the replicate and `g` is predictable. The betting and
Catoni factors need only a conditional mean and a conditional bound or
variance, not i.i.d. samples. So `run_test` applies unchanged. (Its fixed-n
fallback at `n_max` also holds for martingale differences, by Azuma–
Hoeffding and conditional Catoni.) The declared range of Z follows from
the declared correction range: `[a + c_lo − w/π, b + c_hi + w/π]`, with
`w = c_hi − c_lo`. The variance declaration used here, (2 sd Z)² on healthy
runs, plays the role of a tuned variance.

Results (`sim_randomized.txt`, 30 trials each, healthy):

| problem | rand2 π=.25, var | PPI π=.25, var | PPI π=.5, var | baseline var | PPI π=.25, bounds | baseline bounds |
|---|--:|--:|--:|--:|--:|--:|
| moons (steps) | 1,567 | **908** | 1,487 | 1,418 | 9,453 | 15,147 |
| linreg | 3,290 | **1,367** | 1,633 | 1,600 | 56,813 | 113,400 |
| MCMC | 116,800 | 112,533 | **62,400** | 51,200 | 688,800 | 627,400 |

The learned predictor helps a lot compared with plain `f_l`. On linreg it
learns to *ignore* `f_l`, cutting sd(Z) from 0.010 to 0.003. But the 1/π
inflation of Z eats most of the gain. The result is 1.6× better than the
var baseline at best (moons), and worse for MCMC. Broken moons ends in a
range violation within about 600 steps. Broken linreg and MCMC fail at
0.8–1.3× the cost of the var baseline, and with bounds alone broken linreg
costs 4× the baseline.

Using `g` inside Design A instead of `f_l` needs `g` frozen while it
serves as level 0. The options are fitting it on pilot runs, or refitting
at epoch boundaries and multiplying the epochs' split-infimum processes,
which is valid because each epoch's process is dominated by a
supermartingale started at 1. I did not prototype this, because the
variance ceiling (0.71 at best) bounds what it could add.

## Design D: certified remaining change (the case that does pay)

`certificate.py`. The procedure is full-batch gradient descent on a fresh
ridge-regression dataset (d = 20, n = 100), with a generous budget of
L = 2,560 steps. The metric is the relative parameter error. At every
checkpoint the run computes `r_l = 2|∇F(w_l)|/μ`, using strong convexity,
and the fact that a gradient-descent step never moves away from the
minimiser. That gives a *sure* interval `[lo, hi] ∋ f_L`. Each replicate
stops at the first checkpoint (5, 10, 20, ... steps) where `hi − lo ≤
width`. The test feeds `hi` to the e-processes that reject "mean ≥ m" and
`lo` to those that reject "mean ≤ m". Stopping each replicate adaptively is
fine here, because validity rests on containment, not unbiasedness. All 600
interval/full-run pairs checked contain `f_L`.

Results (`certificate.txt`, 40 trials; cost in steps, with an evaluation
counted as one step):

| | healthy: replicates × steps each = cost | broken (labels halved): cost |
|---|--:|--:|
| baseline, full runs, bounds | 74.8 × 2,570 = 192,236 | 33,410 (fail) |
| baseline, full runs, var (2 sd)² | 5.1 × 2,570 = 13,107 | 17,348 (fail) |
| certified, width 0.02, bounds | 77.7 × 22.4 = **1,743** (110×) | 304 (fail; 110×) |
| certified, width 0.005, bounds | 75.6 × 29.2 = 2,207 (87×) | 426 |
| certified, width 0.001, bounds | 74.7 × 42.6 = 3,178 (60×) | 561 |
| certified, width 0.005, var | 5.0 × 29.5 = **147** (89× the var baseline) | 214 |

At budgets of 0.1, with `E f_L` placed on the BAD boundary and on the OK
boundary, 300 trials each gave 0 false passes and 0 false failures.

Nothing is trusted beyond what the baseline trusts. The certificate is a
proof, not a declaration. The gain is `C_L / C_{l(width)}` and scales with
how generous the step budget is. This is the mechanism to build the
multi-fidelity API around for solvers, optimisers with convergence
certificates, and anything with a computable a-posteriori error bound.
Neural-network training lacks such a certificate. For it, the declared
remaining-change range of Design A is the trusted stand-in.

## Error rates (budgets failure_prob = miss_prob = 0.1)

`sim_errors.py --trials 300`. The nulls are built from the healthy bank (see
its docstring), using the cheapest Design A of each problem.

End to end (P(pass) must be ≤ 0.1 on the pass-side nulls, and P(fail) ≤ 0.1
on `ok`). Costs are in steps.

| problem | null | design: P(pass) / P(fail) / P(violation), full runs | baseline: P(pass) / P(fail), runs |
|---|---|---|---|
| moons | shift to BAD | 0 / 1 / 0, 7.0 | 0 / 1, 8.3 |
| moons | flatten corrections | 0 / 1 / 0, 10.0 | 0 / 1, 8.2 |
| moons | collapse (declaration false) | **0.79** / 0 / 0.21, 1.9 | 0.023 / 0.98, 133 |
| moons | shift to OK | 1 / 0 / 0, 5.1 | 1 / 0, 52 |
| linreg | shift / flatten | 0 / 1 / 0 | 0 / 1 |
| linreg | collapse (declaration false) | **0.94** / 0 / 0.06, 2.2 | 0.030 / 0.97, 487 |
| linreg | shift to OK | 1 / 0 / 0, 12.8 | 1 / 0, 176 |
| MCMC | shift / flatten | 0 / 1 / 0 | 0 / 1 |
| MCMC | collapse (declaration false) | **0.79** / 0 / 0.21, 2.9 | 0.047 / 0.95, 97 |
| MCMC | shift to OK | 1 / 0 / 0, 3.2 | 1 / 0, 48 |

At a BAD boundary the tolerance rule rarely agrees with a pass, so these
end-to-end rates sit far below the budget whatever the evidence does. The
anytime-valid core is checked directly, by never stopping and recording
whether the evidence *ever* crossed its threshold within 150 replicates:

- On the bank nulls with true declarations, the crossing rate is 0.000 for
  all 9 pass-side and 3 OK nulls. With the false declaration, under
  collapse, it is 0.66 for moons, 0.60 for linreg and 0.21 for MCMC, so the
  check does have power.
- `sim_stress.py` gives the sharp check. Both levels are two-point
  distributions at the ends of their declared ranges, where betting is an
  exact martingale. The means sum exactly to the BAD boundary, split three
  ways, and the cost ratio is 1:10. Over 400 trials per row the crossing
  rate is 0.020–0.037 under both greedy and MLMC allocation, against
  β = 0.1 (`sim_stress.txt`).

Read with the theorem: the `collapse` rows are the late-failure adversary.
It violates the declared range, so the guarantee is void, and the test
passes 79–94% of the time because it sees only 2–3 full runs. The
baseline sees 97–490 full runs and passes 2–5% of the time. This is
the price of the 6–8× gain, made explicit.

## Guarantees against late failures, by design

| design | assumptions (checked / trusted) | late failure that the declarations allow | late failure that violates them |
|---|---|---|---|
| baseline | bounds checked | caught at rate 1 − β | n/a |
| A, bounds-only correction | all checked | caught at rate 1 − β, at ≥ floor full runs | n/a |
| A, declared remaining-change range | range checked on full runs only, trusted on truncated runs; variance trusted | caught at rate 1 − β | caught only if a full run shows it: escapes w.p. (1 − q)^{N_L}, with N_L ≈ 1–3 |
| A + `min_full_runs = n` | as above | 1 − β | escapes w.p. ≤ (1 − q)^n; n = floor restores full protection (and the baseline's cost) |
| B, Rhee–Glynn | bounds/variance of Z (Z checked per sample; the variance trusted) | 1 − β | n/a (only full-range bounds) |
| C, PPI randomized | correction range (checked on continued runs), variance of Z trusted | 1 − β | escapes w.p. (1 − q)^{# continued runs} |
| D, certificate | none beyond bounds; the certificate is proven | not possible: the interval contains f_L | not possible |

## API sketch

The test function yields checkpoints. The framework fixes each replicate's
horizon before calling it, so a truncated run is literally the prefix of
the full one, with no rng copying:

```python
from pytest_stochastic import stochastic_test, Fidelity

@stochastic_test(
    expected=0.90, atol=0.03, bounds=(0, 1), side="greater",
    fidelity=Fidelity(
        checkpoints=(10, 300),                 # cheap level(s), then the claim's horizon
        remaining_change={10: (0.0, 0.25)},    # f_300 - f_10 in this range; checked on full runs
        remaining_variance=None,               # optional, trusted (or found by --stochastic-tune)
        min_full_runs=1,                       # raise to guard against late failures
    ),
)
def test_training(rng, horizon):
    model = init(rng)
    for step in range(1, horizon + 1):
        train_step(model, rng)
        if step in (10, 300):
            yield step, accuracy(model)
```

- The engine is `MultilevelTest`, with greedy allocation (chosen from past
  data only) and the existing pass/fail rules and reporting. Report lines
  would look like `n=54+3/...`, and a violation raises
  `PropertyViolationError` saying something like "f_300 − f_10 = −0.31 on
  run 2, outside remaining_change=(0, 0.25)".
- Certificates: `yield step, value, (lo, hi)`, where `(lo, hi)` is a
  guaranteed range for the final value. With
  `Fidelity(..., certified=True, width=...)` the framework stops pulling
  from the generator once `hi − lo ≤ width` (Design D). Here, and only
  here, a replicate may stop early based on its own values.
- Randomized and learned-proxy variants (B, C) need no engine change. They
  are a wrapper that turns the generator into a sampler returning Z, with
  `continue_prob=π` and an optional `predictor=`.
- Tune mode could record the observed range and variance of
  `f_L − f_l`, with a margin, in `.stochastic.toml`. It would carry the
  same trust status as a tuned variance.
- One rule the API must enforce: whether a replicate continues past `l` may
  not depend on what that replicate has shown, except under a certificate.
  Otherwise the correction samples are biased.

## Limitations and caveats

- No fixed-n fallback in `MultilevelTest`. Tests that hit the cost cap
  (200 × C_L) are reported as undecided. A real version needs one, for
  example per-level Hoeffding bounds combined by a union bound.
- The declared correction ranges are rounded-up maxima of 1,500 healthy runs
  of the same bank used for the costs. A real user would declare them from
  fewer runs, or from domain knowledge.
- The bank resamples 1,500 replicates. Costs are therefore those of the
  bank's distribution, spot-checked through the baseline's agreement with
  BRIEF.md.
- Only two-level PPI is tried, and only per-replicate randomization. Gains
  from richer predictors are capped by the variance ceiling above.

## Reproduce

```sh
uv run python research/efficiency/multifidelity/bank.py            # ~2 min, writes bank.npz
uv run python research/efficiency/multifidelity/explore.py         # level statistics
uv run python research/efficiency/multifidelity/variance_budget.py # -> variance_budget.out
uv run python research/efficiency/multifidelity/check_factors.py   # exact checks
uv run python research/efficiency/multifidelity/sim_levels.py --trials 40      # -> sim_levels.txt (~25 min)
uv run python research/efficiency/multifidelity/alloc_compare.py   # -> alloc_compare.txt
uv run python research/efficiency/multifidelity/sim_randomized.py --trials 30 --header  # -> sim_randomized.txt
uv run python research/efficiency/multifidelity/sim_errors.py --trials 300     # -> sim_errors.txt
uv run python research/efficiency/multifidelity/sim_stress.py --trials 400     # -> sim_stress.txt
uv run python research/efficiency/multifidelity/certificate.py --trials 40     # -> certificate.txt
uv run python research/efficiency/multifidelity/overhead.py        # -> overhead.txt
```
