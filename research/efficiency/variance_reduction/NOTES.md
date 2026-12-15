# Variance reduction, made anytime-valid

Thread: classical variance reduction (control variates, antithetic and
common random numbers, stratification, randomized QMC, conditional Monte
Carlo, coupled regression tests), made valid under continuous monitoring and
generic over the procedure.  Every number below is printed by a script in
this directory. The commands are at the end.

## Summary

- Every scheme here can be made valid, and the construction is short. A
  control variate is a two-dimensional bet: on `X` and on side information
  whose mean is known. A block of coupled runs (antithetic, stratified,
  RQMC) is one i.i.d. replicate with an unbiased mean. A coupled regression
  test is a test on a paired difference. The exact `E[exp g] <= 1` checks and
  the simulated error rates all come out within budget.
- **On the shared problems with `bounds` only, none of them helps: 0.95-1.0x.**
  That isn't a tuning failure. All six decisive e-processes are
  *range-limited*: the run-to-run variance `s^2` is 0.00004-0.16 times
  `g r` (g = gap to the null, r = distance from the null to the edge of the
  declared range). In that regime the betting e-process grows at about
  `g / r` whatever the variance, so removing variance buys nothing. A
  control variate or pairing also *widens* the range of the adjusted
  statistic, which costs a few runs. The bounds-only floor
  `ln(1/beta) / ln(x/m)` is attained by a law that collapses on a fraction
  of seeds independently of everything else, and that law is consistent
  with any control variate, coupling or block information. So nothing in
  this thread can go below the floor without a trusted assumption.
- With a declared (trusted) variance, the gains on the shared problems are
  1.2-1.4x (moons 4.7 -> 4.0 runs, MCMC 6.0 -> 4.5, linreg broken 5.8 -> 4.2).
  The baseline is already at 2-20 runs there, and the auxiliaries in
  `problems.py` are weak.
- **Large gains (10-100x) appear when a test is variance-limited**, which in
  practice means a declared variance together with a tight tolerance
  relative to the run-to-run spread. The typical case is a *regression*
  claim, "the new code matches the reference within delta". There, common
  random numbers reduce Var(D) 114x (moons, lr 0.5 -> 0.45) and 107x (linreg,
  lr 0.02 -> 0.018), but only 3x for MCMC (step 1.5 -> 1.4). A declared-variance
  regression test then needs 5.3 pairs instead of 228 (moons) and 3.2
  instead of 40 (linreg). A linearised-SGD surrogate is a control variate
  with r = 0.96 (13x less variance). Antithetic MCMC proposals give 8x less
  variance per run, and scrambled-Sobol blocks give 2x (moons) and 1.5x (MCMC).
- Two ways to get it wrong, both demonstrated. (1) A "control variate" whose
  mean is a property of the *target* rather than of the random inputs
  (chain fraction right of 0.5) lets the broken MCMC sampler pass 100% of
  the time. (2) A residual variance profiled on healthy code but violated by
  the bad code gives a false-pass rate of 27% against a budget of 10%. Under
  CRN this is the natural failure: bugs destroy the coupling.

## 0. The regime that decides everything

For the e-process that decides a test, the best capped bet
`lam <= 1/r` grows at about

```
g / r            if s^2 <= g r     range-limited: s^2 hardly matters
g^2 / (2 s^2)    if s^2 >= g r     variance-limited
```

so the runs needed are about `r ln(1/beta) / g` or `2 s^2 ln(1/beta) / g^2`.
Variance reduction by a factor `k` helps only in the second regime, and only
until `s^2 / k` reaches `g r`. With a declared variance (Catoni factor), the
runs needed are about `2 v ln(1/beta) / g^2` with no range term. There,
reducing `v` pays off down to the ~2-run minimum of the mixture.

`regime_table.py`, shared problems (full pools, 2000 runs each):

| problem | variant | decides | g | r | s^2 | s^2/(g r) |
|---|---|---|--:|--:|--:|--:|
| moons_mlp | healthy | pass | 0.109 | 0.84 | 2.8e-4 | 0.0031 |
| moons_mlp | broken | fail | 0.075 | 0.10 | 1.2e-3 | 0.16 |
| linreg_sgd | healthy | pass | 0.037 | 0.96 | 1.3e-6 | 4e-5 |
| linreg_sgd | broken | fail | 0.037 | 0.02 | 5.4e-5 | 0.073 |
| metropolis_mean | healthy | pass | 0.300 | 4.2 | 4.5e-3 | 0.0036 |
| metropolis_mean | broken | fail | 0.560 | 4.5 | 4.0e-3 | 0.0016 |

`regime.py` makes this concrete with a synthetic statistic
`X = mu + sigma (rho Z + sqrt(1-rho^2) W)` and a bounded control variate `Z`
of known mean. The table gives passing runs, mean of 20 trials. "pred" is
`ln(1/beta)` over the best constant-bet growth rate. "bnd" is bounds only
(this thread's engine; "cv" mixes c = 0 with the predictable c, "shrink"
also mixes in c/4 and c/2). "var" is the unmodified framework with bounds
and variance (2 sd)^2 of X or of Y = X - c*Z.

| regime | rho | pred plain | pred cv | bnd plain | bnd cv | bnd shrink | var plain | var cv |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| range-limited (moons-like) | 0 | 37.5 | 37.5 | 43.1 | 43.1 | 43.1 | 4.7 | 4.7 |
| | 0.9 | 37.5 | 38.7 | 43.0 | 43.5 | 43.5 | 4.9 | 3.0 |
| | 0.99 | 37.5 | 38.9 | 42.9 | 43.5 | 43.5 | 4.7 | 2.0 |
| variance-limited (s^2/(g r) = 4.2) | 0 | 949 | 949 | 1509 | 1460 | 1506 | 1612 | 1612 |
| | 0.5 | 926 | 704 | 1109 | 885 | 898 | 1206 | 863 |
| | 0.9 | 953 | 241 | 1223 | 294 | 303 | 1272 | 287 |
| | 0.99 | 973 | 197 | 1248 | 263 | 260 | 1479 | 106 |
| | 0.999 | 941 | 193 | 1223 | 260 | 258 | 1315 | 13 |

Read it this way. Under bounds, a control variate is worth up to
`min(1/(1-rho^2), 2 s^2/(g r_Y))`. Here that is 4.7x, capped by the wider
range `r_Y` of the adjusted statistic. Shrinking the coefficient doesn't
help. Under a declared variance the gain is `1/(1-rho^2)`, here 100x at
rho = 0.999.

## 1. Control variates with known means

### Construction and validity

Replicate `i` returns `X_i` in `[a, b]` (checked) and auxiliaries `Z_i` in a
declared box `[zlo, zhi]` (checked), with `E Z = zeta` known up to `+-eps`.
`Z_i` must be a function of the replicate's random inputs only (see the
trap in 1.4). With `c_i` fitted by least squares on replicates `1..i-1`:

```
Y_i = X_i - c_i . (Z_i - zeta)        E[Y_i | F_{i-1}] in mu +- |c_i| . eps
Y_i in [a - max_box c_i.(z - zeta), b - min_box c_i.(z - zeta)]   (predictable)
factor  1 + lam_i (Y_i - m_i),  m_i = m + |c_i|.eps,  lam_i = min(lam_j, 1/(m_i - y_lo_i))
```

Under `H: mu <= m`, on the event that every `|E Z - zeta| <= eps`, the factor
has conditional mean `1 + lam_i (E[Y_i|F_{i-1}] - m_i) <= 1`, because
`lam_i >= 0` is predictable. It is non-negative because `lam_i` is capped by
the predictable range. Each grid component is therefore a test
supermartingale, and so is the fixed equal-weight mixture with the plain
(c = 0) process. The `eps` event costs `delta_zeta`, taken from both budgets
by a union bound. Equivalently, the factor is a two-dimensional bet
`1 + lam (X - m) - lam c.(Z - zeta)`, whose optimal growth is never below
that of the best bet on `X` alone. (`anytime.py`.)

**Exact check** (`check_validity.py`, 20,000 random discrete joint laws
of (X, Z) with `E X` exactly on the null boundary, 1-3 auxiliaries, arbitrary
`c` up to 100 in size, misdeclared `zeta` within `eps`). The maximum over
components of `E[factor]` is 1 + 7e-14 (rounding), and the minimum factor is
0 (the bankrupt edge, as in the framework).

**Simulated error rates** (`error_rates.py`, budgets 0.1/0.1, 400 trials,
data drawn from finite tables whose means sit exactly on the boundary):

| law | mean on | P(wrong verdict) | P(e-process ever crossed) |
|---|---|--:|--:|
| smooth, corr 0.95, variance-limited claim | BAD boundary | 0.050 | 0.050 |
| | OK boundary | 0.037 | 0.037 |
| two-point X = 1{Z > q}, corr 0.87 | BAD boundary | 0.052 | 0.052 |
| | OK boundary | 0.077 | 0.077 |

### 1.1 Measured on the shared problems

`gains.py`: 20 trials, each a fresh random order of the 2000-run pools of
`collect.py`. The table gives mean runs to verdict. All verdicts were correct
(healthy passes, broken fails, 100%). The "framework" column is the
unmodified `run_test`, and this thread's engine with c = 0 reproduces it
exactly, run for run. "given" uses `problems.py`'s `aux`. "all" adds the
reference-net accuracies (moons), the linearised surrogate (linreg) and
mean log-uniform (MCMC). "var" declares (2 sd)^2 from a 40-run pilot
(Y: fixed c fitted on the same pilot, bounds widened to Y's range).

| problem | variant | framework | cv given | cv all | var X | var cv | var RB |
|---|---|--:|--:|--:|--:|--:|--:|
| moons | healthy | 43.9 | 46.6 | 48.6 | 4.7 | 4.0 | |
| moons | broken | 37.8 | 39.2 | 39.2 | 21.6 | 18.4 | |
| linreg | healthy | 141.6 | 145.2 | 143.0 | 2.0 | 2.0 | |
| linreg | broken | 19.6 | 20.2 | 20.2 | 5.8 | 4.2 | |
| MCMC | healthy | 79.0 | 81.2 | 81.7 | 6.0 | 4.5 | 5.9 |
| MCMC | broken | 174.9 | 178.7 | 178.8 | 10.2 | 8.3 | 10.1 |

Extra work for the "all" auxiliaries, measured in procedure steps per run:
2.9 for moons (two forward passes of a fixed net) and 19.2 for linreg (the
surrogate recursion), against 348 and 800. Under bounds the CV costs 1-5
runs: ln 2 for the mixture, plus the wider range. Under the declared
variance it saves 15-28%, except linreg healthy, which is at the 2-run
minimum.

Correlations with the final metric (healthy pools, 2000 runs):

| problem | auxiliary (function of inputs, known mean) | r |
|---|---|--:|
| moons | label_frac, w1_sq, w2_sq, test_label_frac (`problems.py`) | -0.01, 0.22, 0.13, -0.02 |
| moons | fixed reference net's accuracy on this run's test set | 0.24 |
| moons | fixed reference net's accuracy on this run's training set | -0.51 |
| linreg | noise_sq_mean, x_sq_mean (`problems.py`) | 0.05, -0.01 |
| linreg | linearised SGD on the same (x_t, eps_t): `(I - lr x^T x/B) -> (1-lr) I` | **0.96** |
| MCMC | prop_mean (`problems.py`) | 0.57 |
| MCMC | mean log u | -0.02 |

The reference-net means are estimated off-line from 10^7 fresh points,
which needs no training: a Hoeffding radius 0.0011 at `delta_zeta = alpha/100`,
folded into the null as above. The linreg surrogate's mean has a closed
form, `lr^2 d sigma^2 (1-(1-lr)^{2T}) / (B (1-(1-lr)^2) ||w*||^2)`.

### 1.2 How much any scheme on a group of inputs can remove

`decompose.py` gives first-order Sobol indices
`S = Var(E[X | U_S]) / Var(X)` by nested sampling (40 x 5). `1/(1-S)` is the
largest variance reduction that *any* control variate, stratification or
QMC acting on that group alone can buy.

| problem | variant | group: S |
|---|---|---|
| moons | healthy | training data 0.49 +- 0.08, init 0.26 +- 0.09, test set 0.05 +- 0.04 |
| moons | broken | training data 0.07, init **0.87** +- 0.06, test set 0.10 |
| linreg | healthy | x_t 0.04, eps_t 0.00 (all interaction: error ~ \|\|L(x) eps\|\|^2) |
| MCMC | healthy | proposal normals 0.55 +- 0.09, accept uniforms -0.03 |

The linreg case shows why the input-group ceiling isn't the end of the
story. Neither group explains anything alone, yet a function of *both*, the
surrogate, has r = 0.96.

### 1.3 What correlates strongly in real training

From the measurements above, in decreasing order of strength:

1. **A cheap surrogate of the procedure run on the same random inputs**
   (r = 0.96 here). Candidates are linearised dynamics, a linear or NTK model,
   a small proxy network, or a closed-form fit, all fed the same data order,
   minibatches and noise. Its mean is computed analytically or by cheap
   Monte Carlo over the input generator, with no expensive training. The
   surrogate must not share the code under test, or a bug would move its
   mean too.
2. **A coupled reference run** (CRN, section 4): r = 0.993-0.997 for
   non-chaotic procedures, but its mean is itself only estimated.
3. **A fixed reference model evaluated on this run's draws**, for evaluation
   noise and data difficulty (r = 0.24 and -0.51 here). This is worth most
   where evaluation noise dominates (RL returns, small evaluation sets,
   sample-based generative metrics). Here evaluation noise is 8% of the
   variance.
4. Summary statistics of the raw inputs (label balance, init norms, mean
   proposal): |r| <= 0.57, usually below 0.25.

### 1.4 Trap: means known for the target, not for the inputs

The MCMC chain's fraction of time right of 0.5 has stationary mean exactly
0.5 and r = 0.985 with the final metric. Used as a "control variate", it
cancels the very bias the test is meant to detect. The broken sampler's
adjusted mean is 0.52 (true 1.06), and it **passes 100%** (`error_rates.py`
3a). The rule is that `E Z` must not depend on the code under test. It
holds for functions of the injected randomness drawn by a trusted generator.
It doesn't hold for anything computed by the code under test, including
stationary or target-distribution identities (Stein / zero-variance control
variates).

## 2. Blocks: antithetic pairs, stratification, randomized QMC

### Validity

- **Block replicates.** If every member of a block of `k` coupled runs has
  the correct marginal law (a law-preserving input map: `z -> -z` for
  symmetric noise, `u -> 1-u`, a scrambled Sobol point set), then the block
  mean is unbiased for `mu`, blocks with independent randomisations are
  i.i.d., and the block mean has the same declared range. The framework's
  e-processes apply unchanged, with one sample per block.
- **Per-member betting on an antithetic pair** is valid iff
  `Cov(X1, X2) <= 0`: `E[(1+lam u1)(1+lam u2)] = 1 + 2 lam E u + lam^2 (Cov + (E u)^2) <= (1 + lam E u)^2`.
  Exact check: max 1 - 1.4e-9 over 20,000 random exchangeable laws with
  `Cov <= 0`, and 1.98 (invalid) with `Cov > 0`. The sign of the covariance is
  a trusted assumption.
- **Stratified cycles** (one draw from each of K equal-probability strata,
  in a fixed order): `E[prod_s (1+lam (X_s - m))] = prod_s (1 + lam (mu_s - m)) <= (1 + lam (mean_s mu_s - m))^K <= 1`
  by AM-GM, for a fixed `lam`. This is valid at cycle ends only. Exact check:
  max 1 - 1.9e-10.

### What they can and cannot buy

For per-run betting, the expected log-wealth `sum_i E log(1 + lam (X_i - m))`
depends only on the *marginal* law of each run, by linearity of
expectation, whatever the coupling between runs. Antithetic, stratified or
QMC sampling therefore leaves the drift, and to first order the stopping
time, unchanged. It only narrows the spread. To turn a variance reduction
into growth you must bet on block means. That helps in the variance-limited
regime and costs up to a factor `k` in the range-limited one, because a block
of `k` runs then gains what a single run would have gained. Post-stratifying
with stratum indicators as control variates is the per-run form of
stratification.

### Measured

`pairing.py` part A, healthy pools. The ratio `k Var(block mean) / Var(X)`
is the variance per run; below 1 is a gain.

| problem | coupling | corr | variance per run |
|---|---|--:|--:|
| moons | init sign flip (tanh net is odd: same function) | 1.000 | 2.00 |
| moons | reflect training noise about the moons | 0.81 | 1.75 |
| linreg | noise sign flip (error is even in eps) | 1.000 | 2.00 |
| linreg | reversed minibatch order | -0.02 | 1.00 |
| MCMC | proposal sign flip | **-0.88** | **0.12** |
| MCMC | `u -> 1 - u` | 0.41 | 1.39 |
| moons | scrambled Sobol over all 9,072 input uniforms, k = 16 | | 0.48 +- 0.09 |
| MCMC | scrambled Sobol over all 16,000 input uniforms, k = 16 | | 0.66 +- 0.12 |

(The +- for RQMC is the standard error of a variance estimated from 60
blocks.) Note that the obvious antithetic maps for training are *useless*
(corr +1). The final loss is even in the noise, and network symmetries map
the run onto itself.

MCMC with antithetic-pair replicates (20 trials):

| replicate | variant | bounds: runs | var (2 sd)^2: runs |
|---|---|--:|--:|
| single run | healthy | 78.2 | 6.0 |
| antithetic pair | healthy | 154.3 | 5.3 |
| single run | broken | 175.7 | 10.4 |
| antithetic pair | broken | 350.1 | 10.0 |

As predicted, pairs double the cost under bounds (range-limited) and give a
small gain under the declared variance, where the 2-run minimum is near.

## 3. Nested / conditional Monte Carlo

**Moons, evaluation set** (`nested.py`). Given the weights `W`, the accuracy
is Binomial(n, p(W))/n, so `Var(X_n) = V_outer + v_inner/n` and every `n`
has the same mean. `n -> infinity` is the Rao-Blackwellised `p(W)`.
Measured: `V_outer` = 2.8e-4 (sd 0.0166), `v_inner` = 0.049. The inner share
at n = 2000 is 8% (healthy) and 6% (broken). The variance-limited optimum is
`n* = sqrt(C_train v_inner / (c_point V_outer)) ~ 3,700` (healthy). Runs to
verdict (400-run pools, 20 trials; work counts 6 checkpoint evaluations, as
`problems.py` does):

| n_test | sd | work/run | bounds runs (healthy / broken) | var runs (healthy / broken) |
|--:|--:|--:|--:|--:|
| 100 | 0.0275 | 302 | 44.9 / 36.5 | 6.5 / 31.1 |
| 500 | 0.0190 | 312 | 44.0 / 36.7 | 5.3 / 24.9 |
| 2000 | 0.0178 | 348 | 44.3 / 36.5 | 4.5 / 20.6 |
| 20000 | 0.0166 | 780 | 44.2 / 36.7 | 4.3 / 19.2 |

So under bounds the evaluation set can shrink 20x for free (13% less work),
and conditioning it away entirely changes nothing. Under a declared variance
the current 2000 is near-optimal.

**MCMC, Rao-Blackwellised chain average.** Replace each state by
`E[x_t | x_{t-1}, y_t] = a_t y_t + (1 - a_t) x_{t-1}`. This is free, since
`a_t` and `y_t` are computed anyway, and it has exactly the same mean by the
tower property (measured `mean(RB - X)` = -1.2e-4 +- 1.1e-4). Variance
ratio: 0.94. Runs: 78.8 vs 79.0 (bounds) and 5.9 vs 6.0 (variance). The
chain's variance comes from mode-switching times, which are driven by the
proposals (S = 0.55), not by the accept/reject uniforms (S ~ 0). There is
no cheap inner randomness to condition away in a single chain.

## 4. Regression testing via coupling (common random numbers)

### Relative claims

Claim: `|E X_new - E X_ref| <= delta`, tested as a stochastic test on
`D = X_new(U) - X_ref(U)`, both codes run on the same injected seed. `D`
is i.i.d. across seeds, its range is `(a - b, b - a)`, and every framework
guarantee applies to `E D` unchanged. Nothing new needs proving. If the
reference's per-seed outputs are cached (keyed by seed and reference
version), a replicate costs one run instead of two.

`pairing.py` part B (400 seeds per pool, resampled with replacement beyond
that; 20 trials; variance from a 40-pair pilot on the benign change):

| problem (benign change) | sd X | sd D indep. | sd D CRN | Var ratio |
|---|--:|--:|--:|--:|
| moons (lr 0.5 -> 0.45) | 0.0186 | 0.0251 | 0.0024 | 114 |
| moons (float64 -> float32) | | | 0 (identical accuracies on all 400 seeds) | inf |
| linreg (lr 0.02 -> 0.018) | 0.00099 | 0.00153 | 0.00015 | 107 |
| MCMC (step 1.5 -> 1.4) | 0.073 | 0.095 | 0.054 | 3.1 |

Pairs to verdict (benign change passes and broken code fails, 100% in every
row; "runs" = pairs with a cached reference, or 2 x pairs with fresh runs):

| claim | independent, bounds | CRN, bounds | independent, var | CRN, var | CRN, declared range |
|---|--:|--:|--:|--:|--:|
| moons, delta = 0.01, benign | 393 | 387 | 228 | **5.3** | 8.5 (+-0.034) |
| moons, broken | 178 | 178 | 19.7 | 5.0 | error (range violated) |
| linreg, delta = 0.001, benign | 3205 | 3196 | 40 | **3.2** | 5.0 (+-0.0022) |
| linreg, broken | 396 | 396 | 5.0 | 3.0 | error |
| MCMC, delta = 0.05, benign | 486 | 478 | 70 | 17.6 | 19.1 (+-0.37) |
| MCMC, broken | 340 | 340 | 16.8 | 8.9 | error |

Under bounds alone, CRN changes nothing (range-limited again: the range of
`D` is twice that of `X`, and `delta` is small). With a declared variance it
gives 4-43x fewer pairs, or 8-86x fewer runs with a cached reference (against
independent pairs with fresh reference runs). A
declared range on `D` (here 3x the pilot's largest `|D|`) does almost as
well. The framework checks a declared range on every sample, and the broken
code tripped it at once.

**The catch** is the BAD side. Both declarations come from profiling the
benign change, and a bug typically *destroys* the coupling (broken moons:
sd D 0.042 against a declared 0.0047). If a bad change shifts the mean only
to the boundary and decouples the runs, the declared variance is false and
the miss guarantee is void. In the simulation (`error_rates.py` 3b), D has
its mean on the BAD boundary and an sd 10x the declaration, and the false
pass rate is **0.27 against a budget of 0.1**. A declared range fails more
gracefully. A frequent violation raises an error, but a rare one (a bug that
breaks 5% of seeds) can go unseen. Making the range fully checked brings
back the floor: rejecting "P(violation) >= p" needs about `ln(1/beta)/p`
clean runs. So **CRN gains rest on a trusted claim about the bad code**:
"a change that matters shifts every seed a little, not a few seeds a lot."

### Absolute claims through an established reference

Suppose `mu_ref` is known only through a confidence interval `[L, U]` (level
`delta_ref`) from `N_ref` earlier runs, and the new code reuses those seeds
with cached reference outputs. Then BAD (`mu_new <= theta`) implies
`E D <= theta - mu_ref <= theta - L` on the interval event, and the test
rejects `E D <= theta - L` at level `beta - delta_ref`. The null now depends
on the same data as `D`. Validity holds anyway because the fixed-grid
betting and Catoni processes are non-increasing in the null (exact check:
0 violations in 5,000 random paths). On `{L <= mu_ref}` the process at
`theta - L` is dominated by the valid one at `theta - mu_ref`, so
`P(false pass) <= beta + delta_ref`. Simulated (400 trials, mean on the BAD
boundary, reused seeds): 0 false passes, with both the bounds and the
variance version, at sd(D) = 0.003 and at sd(D) = 0. The betting interval
is conservative. P(L > mu_ref) was 0/400 at `delta_ref = 0.05`.

Moons (`pairing.py` part C, reference = 2000 runs, 99.9% interval
[0.9446, 0.9504]): the absolute claim `E X >= 0.90` costs 53 runs with bounds
on D (vs 44 on X: wider range) and **2.0 runs** with the variance of D
declared (vs 4.7). The broken code never passes. This pays off when one
expensive reference study (nightly, or accumulated across CI history) is
amortised over many cheap CI runs. It carries the same trust caveat as
above.

## API sketch

```python
@stochastic_test(
    expected=0.90, atol=0.03, bounds=(0, 1), side="greater",
    # known-mean auxiliaries: declared range (checked) and mean, exact or with a radius
    control_variates={"ref_acc": dict(bounds=(0, 1), mean=0.9362, mean_tol=1.1e-3)},
)
def test_training(rng, record):
    data = make_data(rng)                       # trusted input generator
    record("ref_acc", REF.accuracy(data.test))  # a function of the inputs only
    return accuracy(train(data, rng), data.test)
```

- The framework mixes the plain e-process with the predictable-c one, so the
  worst case is ln 2 nats, about 1-5 runs. A predictable switch (use `c` only
  once past data predict a higher growth rate) avoids even that.
- `mean=` may instead be `mean=estimate(fn, n)`: the framework draws inputs
  only, evaluates `fn` `n` times without training, and charges the interval
  to the budgets. Tune mode is the natural place for this.
- With a declared variance, tune mode would fit `c` and declare the
  *residual* variance. The docs must then say that the residual variance has
  to hold for broken code too (section 4, "the catch").
- Regression tests: `reference=train_v1` (run on the same seed, CRN) plus an
  optional `reference_cache=` of per-seed outputs and, for absolute claims,
  the reference's interval. The claim is then about `E D`.
- Blocks: `replicate="antithetic"` with a user-supplied law-preserving map,
  or `"rqmc", k=16` with the framework handing out scrambled-Sobol uniforms.
  Recommend these only with a declared variance. Under bounds they cost up to
  k times more.

## Reproduce

All from the repo root, in this order (collect.py first, about 5 minutes; the
others 1-8 minutes each):

```sh
uv run python research/efficiency/variance_reduction/vr_problems.py     # replay == problems.py
uv run python research/efficiency/variance_reduction/collect.py         # pools/*.npz
uv run python research/efficiency/variance_reduction/check_validity.py  # exact E[exp g] checks
uv run python research/efficiency/variance_reduction/regime_table.py
uv run python research/efficiency/variance_reduction/regime.py --trials 20
uv run python research/efficiency/variance_reduction/gains.py --trials 20
uv run python research/efficiency/variance_reduction/decompose.py
uv run python research/efficiency/variance_reduction/pairing.py --trials 20
uv run python research/efficiency/variance_reduction/nested.py --trials 20
uv run python research/efficiency/variance_reduction/error_rates.py --trials 400
```

Outputs as run are in `out_*.txt`. Wall time follows work: every method here
adds less than 3% of a run's work (the moons and linreg auxiliaries), or
nothing (RB, CRN with a cached reference). Speed-ups in runs are therefore
speed-ups in wall time.

## Limitations

- The pools are resampled (a fresh permutation per trial; past 400 seeds
  the regression and nested tables resample with replacement). The run
  counts are those of the empirical distribution, which is close to, but not
  exactly, a live run.
- The engine (`anytime.py`) implements only the betting family with
  predictable ranges. Catoni / sub-Gaussian factors with a predictable `c`
  would need a trusted bound on the *conditional* variance of `Y_i` for
  every `c` (for example a declared covariance matrix of `(X, Z)`). The
  declared-variance results here therefore use a coefficient fixed on a
  pilot.
- A generic, framework-level antithetic rng (complementing the bit stream,
  which preserves the law of any procedure) wasn't tried. Numpy offers no
  pure-Python bit-generator hook.
