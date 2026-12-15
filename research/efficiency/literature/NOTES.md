# Literature survey: making expensive stochastic tests cheaper without losing validity

Thread: `literature`. No simulations; the only numbers of my own are closed-form
calculations in `numbers.py` (`uv run python research/efficiency/literature/numbers.py`).

How sources were checked, marked on every entry:

- **[abstract]** read the arXiv/publisher abstract page;
- **[text]** read the relevant part of the paper itself (PDF/HTML);
- **[memory]** citation or result from my own knowledge, *not* checked against the source in this session;
- **[derived]** my own argument, not taken from any paper.

## Framing: where can an order of magnitude come from?

The framework's e-processes are already near the information limit for what is
declared. Clerico (below) shows coin-betting is optimal among e-value methods for
a bounded mean, and the lower bound of Agrawal, Ram & Ramdas (below) matches
the floor in the brief (`ln(1/β)/ln(x/m)` full runs, 38 for moons at β=0.01).
So the literature points to four levers, and only four:

1. **More information per run.** Side information with a *known* mean (control
   variates), or cheap correlated proxies whose mean is learned along the way
   (PPI and multi-fidelity). Gains go as `1/(1-ρ²)` in variance, and only where
   variance limits the run count. None of them move the bounds-only floor
   (§9).
2. **More assumptions.** Declared, trusted structure that rules out the
   "collapses on 1 seed in 8" alternative: variance, a conditional range given a
   proxy, monotonicity of a best-so-far metric. This is where order-of-magnitude
   cuts in run *count* come from. The framework already shows 44 → 6 for moons
   with `variance`.
3. **A different claim.** Quantiles instead of means, or a model instead of a
   procedure. These change what is certified, but need no assumptions.
4. **Parallelism.** Wall time ÷ K with K workers, exactly valid when the
   e-process consumes results in seed order. This is the only lever that gives an
   order of magnitude in *wall time* with neither assumptions nor a change of
   claim.

---

## 1. Anytime-valid inference with auxiliary / side information

**Lindon, Ham, Tingley, Bojinov. "Anytime-Valid Linear Models and Regression
Adjusted Causal Inference in Randomized Experiments."** arXiv:2210.08589 (v5,
2025). The CRAN `avlm` manual cites a JASA 2026 version titled "Anytime-Valid
Inference in Linear Models with Applications to Regression-Adjusted Causal
Inference" [abstract + text §4; the journal version is from the CRAN manual only,
not verified].

- *Result:* Thm 4.1. Under `y_i ~ N(x_i'β + z_i'δ, σ²)` i.i.d., with a right-Haar
  prior on the nuisance `(β, σ²)` and a `N(0, σ²Φ⁻¹)` mixture on δ, the Bayes
  factor is a test martingale for `δ = 0`. It has a closed form in the OLS
  t/F statistic (eq. 10, a ratio of multivariate-t densities) and is GROW/REGROW
  optimal. Thm 4.2 gives the growth rate `log(1 + ξ'Ωξ)`. A heteroskedasticity-robust
  version (§5 onwards) is only an *asymptotic* e-process.
- *Validity:* the exact part needs Gaussian homoskedastic linear errors. The
  robust part is asymptotic. Covariates may arrive with the data; the test is
  anytime-valid.
- *Plug-in:* not as is. The framework's guarantees are non-asymptotic and
  nonparametric, so the Gaussian model would be a new trusted declaration
  ("final metric is Gaussian given these covariates"). What carries over is the
  idea of adjusting for covariates through an invariant or sufficient statistic
  and paying nothing for the nuisance coefficient.
- *Gains:* the motivation is the usual `1-R²` variance reduction from regression
  adjustment. I found no headline number in the abstract.

**Waudby-Smith, Arbour, Sinha, Kennedy, Ramdas. "Time-uniform central limit
theory and asymptotic confidence sequences."** *Ann. Statist.* 52(6):2613–2640,
2024 (arXiv:2103.06476, earlier titled "...with applications to anytime-valid
causal inference") [abstract].

- *Result:* asymptotic confidence sequences (AsympCS) from strong approximation
  plus Robbins' normal mixture, combined with doubly-robust (AIPW) pseudo-outcomes,
  give continuously monitorable CSs for the ATE.
- *Validity:* asymptotic, under CLT-type conditions. Nuisance regressions must be
  fit predictably (on past data) or by cross-fitting.
- *Plug-in:* this is the template for "regression-adjust with a predictable
  outcome model". For our finite-sample guarantees the useful part is the
  construction, not the boundary: a pseudo-outcome
  `ψ_i = f_{i-1}(X_i) + (Y_i − f_{i-1}(X_i))·(design weight)` whose conditional
  mean given the past is exactly the target. Any non-asymptotic e-process
  (betting, Catoni) can then be run on ψ. The ranges of ψ must come from declared
  bounds.
- *Gains:* not quantified in the abstract.

**Waudby-Smith, Wu, Ramdas, Karampatziakis, Mineiro. "Anytime-valid off-policy
inference for contextual bandits."** arXiv:2210.10768 (v3 2024; a manuscript
for the ACM/IMS *J. Data Science*; publication year not verified) [abstract].

- *Result:* CSs for off-policy values via doubly-robust, predictable-plug-in
  betting. They hold at arbitrary stopping times, need no known bound on the
  importance weights, and adapt to the variance.
- *Plug-in:* this is the closest existing *nonparametric, non-asymptotic* use of
  predictable regression adjustment inside a betting e-process. It is the
  pattern to copy for control variates in pytest-stochastic (see the API sketch
  in §8).

**Control variates with a known mean in a betting e-process** [derived; standard
CV algebra, and I found no paper that does this exact construction]. Let `A_i`
be an auxiliary with exactly known mean `a₀` (the `aux` of `problems.py`). Then
`Y_i − c·(A_i − a₀)` has the same conditional mean as `Y_i` for any `c` fixed in
advance, or predictable. Taking the mixture over a fixed grid of `(λ, c)` keeps
the framework's "no predictability conditions" property. The bounds of the
adjusted statistic follow from declared bounds on A and Y, so they are checked
at run time, but the range widens by `|c|·range(A)`. The variance gain is at
most `1/(1-ρ²)`. With `|ρ| ≤ 0.15` (moons) that is ≤ 2%, and with `ρ = 0.45`
(MCMC) ≤ 25%. Real but small.

**Stratification.** Spertus, Sridhar, Stark, "Sequential stratified inference
for the mean", arXiv:2409.06680 (2024/25) [abstract]: finite-sample,
nonparametric, anytime-valid tests of a bounded mean under stratified sampling.
They combine strata by union-intersection, with betting inside each stratum.
Turner & Grünwald also have stratified anytime-valid CSs for count data
[abstract snippet only]. This plugs in if a random input with known stratum
probabilities explains much of the variance, for example the dataset draw. Per
Jordan (§6), seed-to-seed variance in standard training has little such
structure, so I expect small gains.

**Comparison audits: the strongest working precedent for "cheap proxy with a
known total".** Stark, "ALPHA: Audit that learns from previously hand-audited
ballots", *Ann. Appl. Stat.* 17(1):641–679, 2023 [abstract]. Risk-limiting
audits are finite-sample anytime-valid betting tests of a bounded mean. In a
*comparison* audit the cheap proxy (the machine-reported vote) is known for
*every* unit, so its population mean is known exactly. Only the discrepancy
`reported − true` is sampled, through a bounded "overstatement assorter". When
the proxy is accurate the assorter is nearly constant above 1/2, and sample
sizes fall by orders of magnitude; the abstract reports up to five orders of
magnitude in some examples, relative to BRAVO. *Lesson:* the big gains came
because the proxy's mean was **known** and its error **bounded and small**. In
our setting the mean of a truncated-run metric is not known; it has to be
estimated from more truncated runs, which is PPI (§2), and the gains shrink to
the `1/(1-ρ²)` regime.

---

## 2. Prediction-powered inference (PPI) and its anytime-valid / active versions

The map onto our problem: X = the cheap truncated run (checkpoint metrics, loss
curve, weights), Y = the full run, f = a predictor of Y from X.

**Angelopoulos, Bates, Fannjiang, Jordan, Zrnic. "Prediction-powered
inference."** *Science* 382:669–674, 2023 [abstract]. The estimator is
`mean_N f(X̃) + mean_n (Y − f(X))`: the proxy mean comes from N unlabeled draws
and the rectifier from n labeled ones. Intervals are valid for any f, and the
guarantees are fixed-n CLT intervals, plus some finite-sample variants [memory].

**Angelopoulos, Duchi, Zrnic. "PPI++: Efficient prediction-powered inference."**
arXiv:2311.01453 (2023) [abstract]. A power-tuned `λ` interpolates between
classical inference and PPI, and is asymptotically never worse than either.

**Zrnic & Candès. "Cross-prediction-powered inference."** *PNAS*
121(15):e2322083121, 2024 [abstract]. Fits f by cross-fitting on the labeled
data instead of needing a pretrained f. For us: f is learned from earlier full
runs.

**Zrnic & Candès. "Active statistical inference."** ICML 2024, PMLR
235:62993–63010 [text, partially]. Label point i with probability `π(X_i)`, and
estimate with `f(X_i) + (Y_i − f(X_i))·ξ_i/π(X_i)`. The oracle optimal rule is
`π(x) ∝ sqrt(E[(Y − f(X))² | X=x])`: continue the runs whose outcome is least
predictable. A sequential version updates π and f on past data and is justified
by a martingale CLT, so it is **asymptotic**. Reported savings: >80% of labels
vs classical, and about 25–60% vs uniform PPI.

**Csillag, Struchiner, Goedert. "Prediction-powered e-values."** ICML 2025,
PMLR 267:11493–11514 [text, partially]. This is the **finite-sample,
anytime-valid** version, and the most directly pluggable result in this
section. Given base e-factors `e_i`, define
`e_i^ppi = e_i(f(X_i)) + [e_i(Y_i) − e_i(f(X_i))]·ξ_i/π_i(X_i)` with
`ξ_i ~ Bern(π_i)`. Thm 2.1: `E[e^ppi | past] = E[e(Y) | past]`, so a product of
them is a test supermartingale whenever the base one is. f and π may be updated
predictably. *Condition:* `e_i ∈ [a_i, b_i]` with `a_i > 0`, and
`π_i ≥ 1 − a_i/b_i` to keep the factors non-negative. Reported gains: 100–1000×
fewer labels in their case studies (1% and 0.5% labelling budgets).

- *The catch for us* [derived]: for the betting factor `1 + λ(y − m)` on [0,1],
  `1 − a/b = λ/(1 + λ(1−m))`, so π must be about λ or more. Large bets, the
  ones that decide a test in tens of runs, force π → 1. Even with a perfect
  proxy (f(X) = Y), the expected number of full runs is
  `π·n = λ ln(1/β) / [(1+λ(1−m)) ln(1+λΔ)]`. That decreases in λ from
  `ln(1/β)/Δ` (λ→0) to `ln(1/β)/ln(x/m)` at the maximal bet. **It never goes
  below the bounds-only floor**, as §9 says it cannot. The 100–1000× gains in the
  paper are in a regime with millions of cheap units and weak per-unit evidence,
  where small λ is optimal anyway.

**Kilian, Cortinovis, Caron. "Anytime-valid, Bayes-assisted,
prediction-powered inference."** arXiv:2505.18000 (2025) [abstract].
Prediction-powered CSs via Ville's inequality and a normal mixture, with a
zero-centred prior on the rectifier. **Asymptotically** valid uniformly over
time.

**Mani, Xu, Lipton, Oberst. "No free lunch: non-asymptotic analysis of
prediction-powered inference."** arXiv:2505.20178 (2025) [abstract]. An exact
finite-sample analysis of PPI++ for means. It beats gold-only only if
`corr(f(X), Y)` exceeds a threshold depending on n, which is `1/sqrt(n−2)` in the
Gaussian case. At the run counts we care about: n=6 needs ρ ≥ 0.50, n=40 needs
ρ ≥ 0.16 (`numbers.py`). With fewer labels it can be strictly worse.

**Plug-in for pytest-stochastic.** Replace "one sample = one full run" by "one
sample = a truncated run to horizon h, continued to the end with probability
π". The test supplies `X` (a `Trace` prefix) and resumes to get Y. The framework
supplies f (fit predictably on earlier full runs, or a fixed `f(X) = X_h`) and
π, and feeds the PP e-factor or the AIPW pseudo-outcome ψ into the existing
mixture. Validity is exact given the bounds; f and π only affect power. The
requirement on users is resumability: the truncated run must be the prefix of the
full run on the same seed, which `problems.py` already arranges.

---

## 3. Multilevel / multi-fidelity Monte Carlo and randomized truncation

**Peherstorfer, Willcox, Gunzburger. "Optimal model management for
multifidelity Monte Carlo estimation."** *SIAM J. Sci. Comput.* 38(5):A3163–A3194,
2016. **"Survey of multifidelity methods in uncertainty propagation, inference,
and optimization."** *SIAM Review* 60(3):550–591, 2018 [text of the survey §3:
eqs. 3.11–3.16 read directly].

- *Result:* control-variate estimator `ȳ_hi(m₀) + Σ α_i (ȳ_lo,i(m_i) − ȳ_lo,i(m_{i−1}))`
  with optimal `α_i = ρ_i σ_hi/σ_i` and sample ratios
  `r_i = sqrt(c_hi(ρ_i² − ρ_{i+1}²)/(c_lo,i(1 − ρ_1²)))`. At equal cost,
  MSE(MFMC)/MSE(MC) is `(sqrt(1−ρ_1²) + Σ_i sqrt(c_lo,i/c_hi · (ρ_i² − ρ_{i+1}²)))²`
  (eq. 3.15), and MFMC wins iff that is < 1 (eq. 3.16).
- *Validity:* unbiased for any surrogate, so no surrogate error bound is needed.
  The analysis is variance-only: no CIs, no finite-sample tails, nothing
  sequential.
- *Gains reported:* "orders of magnitude" in PDE examples where ρ is very near 1
  and surrogates are 10³× cheaper.
- *On our numbers* (`numbers.py`, ρ from BRIEF.md, moons): with separate draws
  MFMC is *worse* than plain MC at every checkpoint (ratio 1.02–1.33). With
  nested costs (the full run contains its own prefix) the best case is 0.97 at
  step 150, a 3% gain [derived formula:
  `(sqrt((1−ρ²)(1−w)) + ρ sqrt(w))²` when `w < ρ²`, else 1]. Even with a *free*
  proxy, a 10× gain needs ρ ≥ 0.949 and 100× needs ρ ≥ 0.995.

**Rhee & Glynn. "Unbiased estimation with square root convergence for SDE
models."** *Oper. Res.* 63(5):1026–1043, 2015 (WSC 2012 version arXiv:1207.2452)
[text of the arXiv version, §2]. `Z = Y_0 + Σ_{n≤N} Δ_n / P(N ≥ n)` with N
independent of the path. Unbiased with finite variance if
`Σ E[Δ_n²]/P(N≥n) < ∞`, and with finite expected cost if `Σ t_n P(N≥n) < ∞`.
The conditions essentially match those for MLMC's square-root rate.

**McLeish. "A general method for debiasing a Monte Carlo estimator."** *Monte
Carlo Methods Appl.* 17(4):301–315, 2011 [abstract]. The same idea for limits of
convergent sequences; the price is higher variance, worst case about 3× the
samples.

**Vihola. "Unbiased estimators and multilevel Monte Carlo."** *Oper. Res.*
66(2):448–462, 2018 [abstract]. A general class containing Rhee–Glynn and
McLeish. Stratified versions are asymptotically as efficient as MLMC.

**Jacob, O'Leary, Atchadé. "Unbiased Markov chain Monte Carlo methods with
couplings."** *JRSS-B* 82(3):543–600, 2020 [abstract]. Coupled chains plus
Glynn–Rhee telescoping give i.i.d. unbiased estimates from short parallel runs.
The CIs in the paper are via the CLT.

**What carries over to us.** Our horizon is finite, so no debiasing is needed;
the full run *is* the target. A randomized truncation level is then just PPI or
MLMC with random allocation: unbiased, bounded if the metric is bounded, but
with range inflated by `1/P(N = L)`. That inflation shrinks the maximal bet in
the betting process. I found **no** paper giving finite-sample or anytime-valid
CIs for MLMC or randomized-truncation estimators. The closest are non-asymptotic
MLMC error bounds (Jourdain & Kebaier) and Bayer–Hoel–von Schwerin–Tempone on
the failure of second-moment stopping rules in the non-asymptotic regime [both
seen in search snippets only, not read]. Exact validity therefore has to come
from bounding the pseudo-outcome and running the framework's own e-processes on
it.

The one place where this family offers an order of magnitude is
**`metropolis_mean`-type problems**: unbiased coupled MCMC turns "one 8000-step
chain" into many short chains that run in parallel. Each estimate is unbiased,
but it is heavy-tailed (the meeting time is random), so it needs a `variance` or
`moment_bound` declaration (Catoni factor), not `bounds`.

---

## 4. Learning-curve extrapolation and early stopping of runs

- **Domhan, Springenberg, Hutter. "Speeding up automatic hyperparameter
  optimization of deep neural networks by extrapolation of learning curves."**
  IJCAI 2015, pp. 3460–3467 [abstract]. A Bayesian ensemble of parametric curve
  families (MCMC) predicts P(final > best so far) and kills hopeless runs. About
  2× speedup of hyperparameter optimization.
- **Swersky, Snoek, Adams. "Freeze-thaw Bayesian optimization."**
  arXiv:1406.3896, 2014 [memory; seen only as cited by others]. A GP with an
  exponential-decay kernel over curves; pauses and resumes runs.
- **Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar. "Hyperband."** *JMLR*
  18(185):1–52, 2018 [memory; JMLR details not verified]. Also Jamieson &
  Talwalkar, AISTATS 2016, on successive halving. Best-arm identification under
  a budget, assuming each curve converges to its limit; no distributional model.
- **Adriaensen, Rakotoarison, Müller, Hutter. "Efficient Bayesian learning
  curve extrapolation using prior-data fitted networks."** NeurIPS 2023 [search
  snippet]. A transformer approximates the posterior predictive of the final
  value.

*Validity for mean testing:* none of these give frequentist guarantees on
E[final]. All are Bayesian under a curve prior, or are selection rules. They
answer "which config is best" and are not calibrated against the
"collapses late on some seeds" alternative that drives our sample sizes. Used as
the *predictor f* inside PPI (§2) they are harmless: any f keeps validity. The
best of them is the natural choice of f.

*What can be made valid* [derived]:

- **As f in PPI or a control variate.** Exactly valid, with gains bounded by the
  `1/(1−ρ²)` analysis above.
- **One-sided dominance.** If the metric is monotone along the run *by
  construction*, for example "best validation accuracy so far" (which is what
  early-stopping practice actually reports), or a training loss under a descent
  method that guarantees monotonicity, then `Y ≥ X_h` almost surely. Any e-process
  that rejects `E[X_h] ≤ m` also rejects `E[Y] ≤ m`, so truncated runs certify a
  `side="greater"` **pass** directly, at cost h/T per run. The floor becomes
  `ln(1/β)/ln(x_h/m)` *truncated* runs. This only helps passes; fails still need
  full runs. The assumption is structural and can be checked per run, as
  `max(curve[:h]) ≤ max(curve)`. This is the only use of truncation I found that
  removes full runs from a bounds-only pass without a statistical assumption.
- **Valid within-run stopping.** Aolaritei & Jordan, "Stopping rules for SGD via
  anytime-valid confidence sequences", arXiv:2512.13123 (2025/26) [abstract]:
  time-uniform CSs on weighted suboptimality (convex, projected SGD) or
  stationarity (smooth nonconvex), built from nonnegative supermartingales on
  observable trajectory quantities. This could end each *run* as soon as it is
  certified converged, so run length becomes adaptive. The certificate is about
  optimization error, not held-out metric, so it fits claims like "the solver
  converges".
- **Valid selection with e-processes.** Adaptive Learn-then-Test (aLTT,
  arXiv:2409.15844) [search snippet] uses e-processes for hyperparameter risk
  control with fewer test rounds. It is related, but about selection.

---

## 5. Batched, parallel and delayed observations; minimum-sample results

**Parallelism with an e-process** [derived from Ville's inequality; standard]:
Ville's inequality holds at any stopping time of the data filtration, so the
e-process may be evaluated after batches. Run K replicates concurrently, assign
seeds in a fixed order, and feed results to the e-process **in seed order**,
waiting for gaps. The verdict is then identical to the serial test's (the
framework's bit-for-bit reproducibility guarantee survives). Wall time is about
`ceil(τ/K)` run-times, and at most K−1 started runs are wasted. For τ=44, K=16
that is 3 rounds instead of 44.
*Pitfall:* feeding results in **completion order** is not valid in general. If
run time correlates with outcome (diverging runs hit NaN-checks early, or run
slowly), the observed sequence is no longer i.i.d. in index order. Lindon &
Kallus treat exactly this for experiments by indexing by calendar time.

- **Lindon & Kallus. "Design-based anytime-valid inference for randomized
  experiments with delayed outcomes and staggered entry."** arXiv:2603.25971,
  PMLR 306 (2026) [abstract]. Treatment-dependent delays break unit-indexed CSs,
  and they use calendar-time-indexed sequences instead.
- **Group-sequential designs** [memory]: Pocock, *Biometrika* 64(2):191–199,
  1977; O'Brien & Fleming, *Biometrics* 35(3):549–556, 1979; Lan & DeMets
  alpha-spending, *Biometrika* 70(3):659–663, 1983; Jennison & Turnbull, *Group
  Sequential Methods*, 2000. These are fixed or planned looks with Gaussian
  (asymptotic) boundaries. They are less flexible than e-processes and give no
  new efficiency for us beyond "look only at batch ends". Under normality they
  are more powerful at a few planned looks, but that needs a normality
  assumption.
- **Sequential Monte Carlo tests** [memory]: Gandy, *JASA* 104(488):1504–1511,
  2009, on uniformly bounded resampling risk. An early example of sequential
  tests with bounded risk for simulation output; the expected cost grows as the
  truth nears the threshold, like our indifference zone.

**Lower bounds on sample size.**

- **Agrawal, Ram, Ramdas. "On stopping times of power-one sequential tests:
  tight lower and upper bounds."** arXiv:2504.19952 (2025, v3 2026) [abstract].
  For any level-α power-one test, `E_Q[τ] ≥ log(1/α) / d(Q, P)`, where d is a KL
  to the (bipolar of the) null, at least `KL_inf`. It is tight in many cases and
  nonparametric. For our bounded case [derived]: Q = point mass at x and the
  null {mean ≤ m on [0,1]} give `KL_inf = ln(x/m)`, which is exactly the
  brief's floor.
- **Clerico. "On the optimality of coin-betting for mean estimation."**
  arXiv:2412.02640 (2024/25) [abstract]. Characterizes *all* valid e-variables
  and e-processes for a bounded (conditional) mean. Coin-betting
  `1 + λ(x − m)` is the minimal complete class. *Implication:* with `bounds`
  alone there is no better e-process to find; only the bet sizing can improve.
- **Orabona & Jun.** *IEEE Trans. Inf. Theory* 70(1):436–455, 2024 [abstract].
  Universal-portfolio betting CSs that are never worse than Bernoulli-KL bounds.
  **Shekhar & Ramdas**, arXiv:2310.01547 [search snippet]: the limiting width of
  betting CIs is below that of empirical Bernstein. Both suggest the remaining
  headroom from better betting is small, a constant factor rather than 10×.

---

## 6. ML-training practice: seed variance and predictability from early checkpoints

- **Jordan. "On the variance of neural network training with respect to test
  sets and distributions."** ICLR 2024, arXiv:2304.01910 [abstract]. Earlier
  titled "Calibrated chaos". Large run-to-run variance on a *fixed test set*,
  but little variance on the *test distribution*. Errors of separate runs are
  roughly independent, and a formula derived from class calibration predicts the
  test-set variance in the binary case. Exceptions he studies: pathological
  instability and distribution shift.
  *Relevance:* much of the spread we pay for is evaluation noise. Evaluating each
  run on more fresh examples is cheap next to training and removes it. That
  shrinks the variance a user can honestly declare, and the betting process
  adapts to the smaller variance automatically. It also says the distribution-level
  variance of standard training is small, which supports `variance`
  declarations. It is not a guarantee, and "pathological instability" is exactly
  the BAD case a test must catch.
- **Summers & Dinneen. "Nondeterminism and instability in neural network
  optimization."** ICML 2021, arXiv:2103.04514 [abstract]. Every source of
  nondeterminism, down to a one-bit change in the initial weights, has a similar
  effect on model diversity, because training is unstable. *Relevance:* common
  random numbers and antithetic seeds cannot couple long training runs, so no
  variance reduction from coupling runs in long training. Coupling can work for
  short horizons and for convex or contractive procedures such as linreg SGD or
  MCMC.
- **Bouthillier et al. "Accounting for variance in machine learning
  benchmarks."** MLSys 2021, arXiv:2103.03098 [abstract]. Data sampling
  (bootstrap) is the largest variance source, ahead of init, order and
  augmentation. Randomizing *all* sources in each run, rather than only the
  seed, gives a better estimator, approaching the ideal one at 51× less compute.
  *Relevance:* this is about getting the right estimand cheaply for *comparisons*.
  It does not shrink our sample size. It does warn that randomizing only the
  seed certifies a narrower claim (as `ml-training.md` already says).
- **Picard. "torch.manual_seed(3407) is all you need."** arXiv:2109.08203, 2021
  [abstract]. Up to 10⁴ seeds on CIFAR-10. The variance is not large, but
  outliers much better or worse than average are easy to find. *Relevance:*
  heavy or lumpy tails across seeds are real, so the bounds-only floor is not a
  pure artefact.
- **Dodge, Ilharco, Schwartz, Farhadi, Hajishirzi, Smith. "Fine-tuning
  pretrained language models: weight initializations, data orders, and early
  stopping."** arXiv:2002.06305, 2020 [text, partially]. Hundreds of BERT
  fine-tunes on GLUE. Early performance correlates highly with final performance
  "part way through the first epoch" on small datasets, and after 2 epochs on
  SST. Diverged runs are recognizable early. Their algorithm starts t runs,
  stops all but the top p at 20–30% of training, and gives small but consistent
  gains in the expected *best* score. *Relevance:* selection, not mean
  estimation. The text gives qualitative correlations only (figures not read).
  It does suggest that *divergence* is detectable early, which a one-sided
  "collapse is visible by step h" assumption could use [derived].
- **Agarwal et al. "Deep RL at the edge of the statistical precipice."**
  NeurIPS 2021, arXiv:2108.13264 [abstract]. With a handful of runs per task,
  use interval estimates (stratified bootstrap [memory]) and IQM. These are
  asymptotic or bootstrap methods, not finite-sample, but they are evidence that
  practitioners accept robust location (IQM, median) claims; compare lever 3.
- **Flaky ML tests.** Dutta, Shi, Misailovic, "FLEX", ESEC/FSE 2021 [abstract]:
  picks assertion bounds by fitting extreme-value tails to observed runs. Dutta,
  Selvam, Jain, Misailovic, "TERA: optimizing stochastic regression tests in ML
  projects", ISSTA 2021 [abstract]: tunes algorithm hyperparameters (iterations
  etc.) of tests for speed subject to a pass-probability target, with a
  2.23× geomean speedup on 160 tests and fault detection kept, by a mutation
  study. Both are heuristic (EVT fit, empirical pass probability), and neither
  gives a finite-sample guarantee. TERA's idea of shrinking the *procedure*
  (fewer epochs, smaller data) is legitimate if the claim is restated for the
  smaller procedure.

---

## 7. Other

- **Quantile claims instead of mean claims.** Howard & Ramdas, "Sequential
  estimation of quantiles with applications to A/B-testing and best-arm
  identification", *Bernoulli* 28(3):1704–1728, 2022 [abstract]. Gives
  distribution-free confidence sequences for any quantile from i.i.d. data, with
  no bounds or variance needed. For us [derived]: "at least half the seeds reach
  accuracy t" is a Bernoulli mean test on `1{Y ≥ t}`, which the framework can
  already run. When every run clears t, the floor is
  `ln(1/β)/ln(1/q_bad)`: **6.6 runs** at β=0.01 with q_bad=0.5, against 37.4 for
  the mean claim (`numbers.py`). The median claim is immune to the
  collapse-on-1-in-8 alternative by definition. That is the point, and it is
  also its weakness: rare collapses are *not* caught. A higher quantile
  (q_bad=0.8) costs about 21 runs.
- **Surrogate endpoints** [memory]: Prentice, *Stat. Med.* 8:431–440, 1989;
  Fleming & DeMets, *Ann. Intern. Med.* 125:605–613, 1996. Decades of clinical
  experience show that a surrogate highly correlated with the outcome can still
  give wrong answers about the effect of interest. This is the cautionary
  analogue of trusting truncated-run metrics as stand-ins for final ones without
  a full-run correction term.
- **Unchecked variance declarations.** Bahadur & Savage, *Ann. Math. Statist.*
  27(4):1115–1122, 1956 [memory]: there is no nontrivial test or CI for a mean
  over all distributions with finite variance. This is why `variance` must be
  *trusted*: no finite number of runs can verify it. A bound on the variance, or
  on support, is what makes inference possible at all.
- **Anytime-valid inference with simulators.** Chen & Weng, "Sim-to-real betting
  on the e-process", arXiv:2606.24038 [abstract; **withdrawn** by the authors,
  content not checkable]. On topic (cheap simulator plus expensive real trials),
  but nothing can be taken from it.
- **Heavy tails.** Wang & Ramdas, Catoni-style CSs (already used by the
  framework). They are the right tool for unbiased-MCMC or Rhee–Glynn-type
  pseudo-outcomes, which are unbounded.

---

## 8. Ranked short list: most promising for this framework

1. **Parallel replicates, consumed in seed order** (§5). Exact, needs no
   assumption, and works for every problem type. It is the only
   order-of-magnitude *wall-time* lever that changes neither the claim nor the
   declarations: 44 runs on 16 workers is 3 rounds. The cost is ≤ K−1 wasted runs
   after the stop. *API:* `@stochastic_test(..., workers=K)` or a
   `parallel=` executor; results buffered by replicate index.
2. **Declarations that remove the collapse alternative**, beyond `variance`.
   (a) Monotone metrics, `Y ≥ X_h` by construction (best-so-far), so truncated
   runs certify passes (§4). This can be checked per run, needs no statistical
   assumption, and saves a factor of T/h in cost on passes. (b) A conditional
   range declaration, `|Y − f(X_h)| ≤ r` (trusted), which turns PPI into an
   exact bounded problem with a small range. Run count then scales with `r²`
   instead of the full range. These are where §9 says the order of magnitude
   must come from, and Jordan (§6) is empirical support that such declarations
   are realistic for stable training.
3. **Quantile reformulation** (§7). About 5× fewer runs (37 → 7 at β=0.01), no
   assumptions, expressible today. It is a different, weaker claim, and the docs
   should say what it misses (rare collapses).
4. **Prediction-powered e-values / AIPW pseudo-outcomes with truncated runs as
   proxies** (§2). Exact (Csillag et al. Thm 2.1, or a bounded pseudo-outcome
   with predictable f, π). Generic: f is any predictor from a `Trace` prefix. The
   gain is only `≲ 1/(1−ρ²)`, and it needs resumable runs. On the shared problems
   the measured ρ gives ≤ 3% (moons), about 0 (linreg) and modest (MCMC). Worth
   having when a user has a ρ ≥ 0.95 proxy; useless otherwise.
5. **Cheaper, less noisy evaluation per run** (Jordan, §6). Large or fresh eval
   sets per run remove test-set noise. This helps the variance-adaptive betting
   process and makes small `variance` declarations honest. Cheap, and needs no
   framework change; it belongs in a docs recommendation.
6. **Control variates with known-mean auxiliaries** (§1). Exact and simple:
   a mixture over a fixed (λ, c) grid on `Y − c(A − a₀)`. But on the shared
   problems |ρ| ≤ 0.45 caps the gain at 1.25×. Low priority.
7. **Unbiased coupled MCMC** (§3), for MCMC-type tests only. Parallel short
   chains in place of one long chain, with Catoni or moment-bound e-processes.

## 9. What the literature says cannot work (or cannot do much)

- **Below the bounds-only floor without extra assumptions.** Agrawal–Ram–Ramdas
  `E[τ] ≥ ln(1/β)/KL_inf`, with `KL_inf = ln(x/m)` here [derived]. Clerico shows
  coin-betting is the complete class. **Side information does not help** against
  this floor [derived]: the null still contains the joint law
  `(X ~ Q_X, Y = x·Bern(m/x))` with Y independent of X. Truncated observations
  then carry zero KL against it, so every unit of evidence must come from full
  runs. The same argument applies to PPI, MLMC, randomized truncation,
  learning-curve extrapolation and regression adjustment. Even a *perfect* proxy
  inside prediction-powered e-values needs ≥ the floor in full runs (§2
  calculation).
- **Two-fidelity control variates need extreme correlation.** MFMC eq. 3.15:
  the gain is at most `1/(1−ρ²)` even with a free proxy. 10× needs ρ ≥ 0.949 and
  100× needs ρ ≥ 0.995. With the measured moons correlations, MFMC with separate
  draws *loses* to plain MC, and the nested design gains ≤ 3%.
- **PPI at small n can hurt.** Mani et al.: PPI++ beats gold-only only when
  `ρ ≥ 1/sqrt(n−2)` (Gaussian), and is provably worse below that.
- **Asymptotic anytime-valid methods are not drop-ins.** Time-uniform CLT CSs,
  Lindon's robust tests, active inference and Bayes-assisted PPI are all valid
  only as n → ∞. At 6–40 runs that approximation is exactly what the framework
  exists to avoid.
- **Variance cannot be verified from data** (Bahadur–Savage). Any assumption
  that buys the big cuts stays *trusted*.
- **Learning-curve extrapolation, successive halving, Hyperband and freeze-thaw**
  give no frequentist guarantee on E[final]. Surrogate-endpoint history shows that
  high correlation does not make a proxy valid.
- **Coupling or antithetic seeds for long, unstable training.** Summers &
  Dinneen: one-bit perturbations decorrelate runs completely.
- **Better betting alone.** Coin-betting is optimal for bounded means
  (Clerico), and betting CIs are already tighter than empirical Bernstein
  (Shekhar–Ramdas). Expect constant factors, not 10×.
- **Feeding parallel results in completion order** is invalid when run time
  depends on outcome [derived].

## Unverified items (read before citing)

- JASA 2026 version of Lindon et al. (CRAN manual only); publication year of
  Waudby-Smith et al. off-policy paper; JMLR details of Hyperband; freeze-thaw
  (Swersky et al.) not opened; Pocock, O'Brien–Fleming, Lan–DeMets, Jennison &
  Turnbull, Gandy 2009, Prentice 1989, Fleming & DeMets 1996, Bahadur–Savage 1956
  are cited from memory.
- Dodge et al. correlation *values* are in figures I did not read; Zrnic & Candès'
  proteomics savings and their non-asymptotic Appendix C were not read; the
  Agrawal–Ram–Ramdas bound was checked against the abstract only, and its
  application to bounded means is my derivation.
- Stark (ALPHA) "five orders of magnitude" is from the abstract and refers to
  ALPHA vs BRAVO when reported shares are wrong but the outcome is right; the
  comparison-audit mechanics described are from memory of the SHANGRLA/ALPHA
  framework.
- All formulas marked [derived], and the closed forms in `numbers.py`, are mine
  and have not been checked by simulation in this thread.
