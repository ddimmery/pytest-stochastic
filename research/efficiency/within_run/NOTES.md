# Within-run evidence and stopping individual runs

Thread: what a single training run tells you beyond its final scalar, and when a
run may be stopped before its horizon without losing the guarantees.

All numbers come from the scripts in this directory (commands at the end); raw
output is in `out/`. Cost is in procedure steps, evaluation included (moons: 2000
test points = 8 steps; online moons: one test point = 1/(3B) of a step). Unless
stated, budgets are the shared ones (`failure_prob=1e-8`, `miss_prob=1e-2`), 20
seeded outer tests per row, and every row reached the correct verdict 20/20.

## Summary

| problem | scheme (claim) | trusted beyond the package | healthy steps (x vs bounds baseline) | broken steps (x) |
|---|---|---|--:|--:|
| linreg | baseline: E[final err] <= .02, bounds | -- | 113,440 | 15,520 |
| linreg | baseline: same, variance (2 sd)^2 | variance | 1,600 | 4,640 |
| linreg | P(err <= .01 by step 400) >= .8, stop at hit | nothing | 1,418 (80x) | 5,200 (3.0x) |
| linreg | same, deadline 200 | nothing | 1,418 (80x) | 2,600 (6.0x) |
| linreg | reach .01 and stay <= .02 for 100 steps, by 400 | nothing | 2,510 (45x) | 3,913 (4.0x) |
| linreg | P(reach .01 by 400) >= .98 (catches 4% bad seeds, like the baseline) | nothing | 16,594 (6.8x) | 2,400 (6.5x) |
| linreg | E[min(tau_.01, 400)]/400 <= .5 | nothing | 764 (148x) | 11,600 (1.3x) |
| linreg | E[best-iterate err] <= .02, stop at err <= .01, variance | variance | 258 (6.2x vs var baseline) | 4,080 (1.1x) |
| moons | baseline (BRIEF): E[acc] >= .9, bounds | -- | 15,277 | 13,676 |
| moons | P(true acc >= .9 certified at a checkpoint, every 50) >= .8 | eval points fresh | 5,480 (2.8x) | 8,781 (1.6x) |
| moons | same, theta = .88, every 20 | eval points fresh | 2,567 (6.0x) | 29,944 (0.46x) |
| online moons | baseline: E[acc_T] >= .93, held-out 2000, bounds | -- | 34,115 | 17,911 |
| online moons | E[window acc] >= .93 from prequential losses | single pass | 33,870 (1.0x) | 16,950 (1.1x) |
| online moons | P(block-50 accuracy >= .93, prequential) >= .8 | single pass | 4,130 (8.3x) | 8,280 (2.2x) |

Two different things produce these factors, and they should not be confused:

1. **Stopping each run early** (exact, no new assumption) cuts steps per run:
   linreg 800 -> 128 (6.2x, the hitting time of the 1% ball), moons 348 -> ~260
   (1.3x; healthy runs are still improving at the horizon), online moons 600 ->
   375 (1.6x).
2. **Changing the run-level statistic** to an indicator or a hitting time cuts the
   number of runs (linreg 142 -> 11), but it changes which procedures count as
   BAD. The bounds-only baseline must catch a procedure that diverges on 4% of
   seeds; the `>= .8 [BAD <= .6]` indicator claim only catches one that fails on
   40% of seeds. With matched sensitivity (`>= .98`) the run count goes back up
   (130), and only factor 1 remains (6.8x). See [the floor](#the-floor-on-the-number-of-runs).

Against the variance-declared baseline (which trusts a variance), the
assumption-free indicator claims cost about the same (1,418 vs 1,600 steps);
adding the variance declaration on top of early stopping (best-iterate row)
gives 6.2x on top of the variance baseline. Within-run evaluation noise turned
out to be almost irrelevant to the outer test (see [negative
results](#negative-results)).

## The floor on the number of runs

A procedure claim is about the distribution over seeds. If the run statistic
has range `[a, b]` and BAD contains "a fraction q of seeds land at the bad end",
any valid test needs at least `ln(1/miss_prob) / -ln(1 - q)` full runs to pass
(n good runs have probability `(1-q)^n` under that BAD law). Nothing observed
inside a run changes this: a run is evidence about its own seed only. For
linreg's baseline claim (range [0, 1], BAD at 0.04, runs at 0.0035) q is about
3.7% and the floor is about 123 runs; the framework uses 142.

So within-run information can do two things: make each run cheaper (stop it
early) and make each run's statistic less noisy. The second barely matters with
bounds alone, because the floor, not the variance, sets the count. Everything
below that reduces the *number* of runs does so by choosing a statistic whose
range is commensurate with the tolerance (an indicator, a hitting time), which is
a decision about what the test should catch, stated in the claim.

## 1. The mechanism: interval-valued run statistics

Each run reports an interval `[lo, up]` for its run statistic Y instead of Y
itself; a run stopped early reports a wider interval. `IntervalSequentialTest`
(`core.py`) is the package's `SequentialTest` with one change: each one-sided
e-process is fed the end of the interval least favourable to rejecting its null
(`lo` for `H: mean <= m`, `up` for `H: mean >= m`). The pass rule needs the
running means of both ends inside the tolerance; the fail rule needs the whole
interval of means outside it. With `lo == up` it is the package's test.

**Lemma 1 (sure intervals).** Every per-sample factor of the package (betting,
sub-Gaussian, Catoni for any p) is non-decreasing in the oriented value
`y = s(x - m)` (checked exactly on fine grids, `exact_checks.py` E1). If
`lo <= Y` surely, then `exp g(lo) <= exp g(Y)` pointwise, so under
`H: E[Y | past] <= m` the substituted process is dominated by the package's test
supermartingale, and Ville's inequality applies unchanged. This holds for every
declared property, including `variance` (which must then hold for Y).
Exact check (E2): over 3000 random discrete joint laws of (Y, lo, up) with
`lo <= Y <= up` and `E[Y]` on the null boundary, the largest one-step
expectation of any component is 1.000000000000.

**Lemma 2 (probable intervals).** If `P(lo > Y) <= delta` and everything lies in
`[a, b]`, then `lo - Y <= (b - a) 1{lo > Y}`, so `E[lo] <= E[Y] + delta (b - a)`.
The betting factor `1 + lam (lo - m')` is linear in `lo`, so with the null
shifted to `m' = m + delta (b - a)` (and `lam <= 1/(m' - a)`) its expectation is
`<= 1 + lam (E[Y] - m) <= 1` under `E[Y] <= m`. Mirror for `up`. This is the
`slack` argument; it is valid for the betting factor only. Exact check (E2):
max one-step expectation 0.99932 with the shift and 3.58 without it, on
adversarial laws where the wrong interval reports `b`. For non-linear factors
(variance/Catoni) use instead a union bound over runs: give run i the level
`delta_i = delta / (i (i+1))`; on the event that all intervals hold (probability
`>= 1 - delta`) Lemma 1 applies, so the total error is at most `beta + delta`.

**When may a run stop?** At any time, by any rule, including one that looks at
the outer test's state: given runs 1..i-1 the rule for run i is fixed, run i's
randomness is fresh, and the interval it reports satisfies the lemma's
hypothesis whatever the rule. Stopping early only costs width. With slack, the
package's fixed-n fallback at `n_max` must be sized for tolerance `tol - slack`
(not implemented in the prototype; capped tests are counted separately below).

## 2. Known solution: statistics that stop at a hitting time (linreg)

When the answer is known, the run's metric (here the relative squared distance
to `w*`) is observed exactly at every step for O(d) work, so any statistic that
is a function of the trajectory up to a stopping time is computed exactly by
stopping there. The package's guarantees apply verbatim (`lo == up`). All of
these are in `core.py`:

| statistic | Y | run stops at | interval when stopped |
|---|---|---|---|
| `Reaches(eps, T)` | 1{err_t <= eps for some t <= T} | first hit, else T | exact |
| `ReachesAndStays(eps, eps2, W, T)` | 1{enters eps-ball and stays in eps2-ball for W steps, by T} | end of first successful stay | exact |
| `HittingTime(eps, T)` | min(tau_eps, T) / T | tau_eps | exact |
| `BestClipped(c, T)` | min_{t <= T} err_t | running min <= c | `[0, running min]` |

Measured (`savings.py --group linreg`, 20 seeds; healthy hits the 1% ball at step
127 median, 162 max over 400 runs; broken never does):

| claim | runs healthy / broken | steps/run healthy / broken | steps healthy / broken |
|---|--:|--:|--:|
| final err, bounds (baseline) | 141.8 / 19.4 | 800 / 800 | 113,440 / 15,520 |
| final err, variance (baseline) | 2.0 / 5.8 | 800 / 800 | 1,600 / 4,640 |
| P(reach .01 by 400) >= .8, **run to 400** | 11 / 13 | 400 / 400 | 4,400 / 5,200 |
| P(reach .01 by 400) >= .8, stop at hit | 11 / 13 | 129 / 400 | 1,418 / 5,200 |
| P(reach .01 by 200) >= .8, stop at hit | 11 / 13 | 129 / 200 | 1,418 / 2,600 |
| P(reach .01 by 400) >= .95 [BAD <= .9] | 50 / 7 | 128 / 400 | 6,396 / 2,800 |
| P(reach .01 by 400) >= .98 [BAD <= .96] | 130 / 6 | 128 / 400 | 16,594 / 2,400 |
| reach .01, stay <= .02 for 100, by 400, >= .8 | 11 / 13 | 228 / 301 | 2,510 / 3,913 |
| E[min(tau_.01, 400)]/400 <= .5 [BAD >= .75] | 6 / 29 | 127 / 400 | 764 / 11,600 |
| E[best err] <= .02, stop at .01, bounds | 169.3 / 28.1 | 128 / 800 | 21,598 / 22,480 |
| E[best err] <= .02, stop at .005, bounds | 146.9 / 28.1 | 160 / 800 | 23,520 / 22,480 |
| E[best err] <= .02, stop at .01, variance (2 sd)^2 | 2.0 / 5.1 | 129 / 800 | 258 / 4,080 |
| E[best err] <= .02, stop at .005, variance | 2.0 / 5.1 | 162 / 800 | 324 / 4,080 |

Wall time follows steps (linreg healthy, on the shared machine under load:
3.24 s per test for the baseline, 0.06 s for the reach claim, 0.01 s for the
hitting-time claim).

What the numbers say:

- Stopping at the hit is worth 800/128 = 6.2x per healthy run whatever the
  claim. A broken run never hits, so it costs the full deadline: **the deadline T
  is part of the claim, and it sets the cost of a failing test**. Set it at
  about twice the healthy hitting time (200 here, giving 6x on broken runs too).
- The best-iterate statistic with bounds loses runs (169 vs 142), because a
  stopped run reports its pessimistic value c = 0.01 instead of ~0.0035; the
  per-run saving still wins (5.3x). With a variance declaration the run count is
  at its minimum anyway and the 6x per-run saving carries through.
- The hitting time is the most efficient statistic for "converges to the known
  solution" on the passing side (6 runs, each stopped at the hit: 148x), because
  its range [0, 1] is commensurate with the tolerance (0.125 of the range). Its
  failing side is expensive (29 runs at the full deadline): the fail process
  must reject "mean <= 0.5" from runs at 1.0, each worth a factor of 2.
- "Reach and stay" guards against runs that touch the target and drift away,
  for W extra steps per run. On linreg nothing drifts: the largest error after
  the first hit, over 400 runs, is 0.0127 (`assumptions.py`).

**The final-iterate claim itself cannot be stopped early without trusting
something.** `assumptions.py`: the error at step t as a stand-in for step 800 is
biased by +0.00294 at t=150, +0.00043 at 200, +0.00012 at 300, +0.00000 (s.e.
0.00006) at 400. So linreg really is stationary from ~300-400, and a declared
"stationary after step 400" would halve the cost of the baseline claim, but that
is a trusted property, not one a run can check. The checked route to it is a
randomized correction (truncated run plus an occasional full run), which is the
multilevel thread's subject.

## 3. Noisy evaluation: certified run statistics (moons)

Without a known solution the run's metric is only estimated. Then a run can
certify a statement about itself with an anytime test on its evaluations, and
report the outcome as a probable interval (Lemma 2).

`CertifiedReaches(theta, K, delta)` (`certify.py`): Y = 1{true accuracy of some
of the K checkpoint models >= theta}. At each checkpoint the model is fixed and
fresh test points are iid 0/1 outcomes, so the package's betting e-process tests
`acc_k <= theta` (certify a hit) and `acc_k >= theta` (certify a miss) at level
`delta/K` each, evaluating 50 points at a time up to 2000. The run reports
`lo = 1{some checkpoint certified above}`, `up = 0` only if every checkpoint was
certified below. By Ville and a union bound over checkpoints,
`P(lo > Y) <= delta` and `P(up < Y) <= delta`; the outer test runs with
`slack = delta`. The run stops at the first certified hit; evaluation of a
checkpoint may be abandoned at any time (that only widens the interval).

Assumed: the test points are fresh draws independent of the training run
(trusted, as in the docs' "testing a trained model" pattern); outcomes in {0, 1}
(checked). Exact check (E3, dynamic programming over the success count): the
probability that a per-checkpoint e-process ever crosses `log(K/delta)` within
2000 points at accuracy exactly theta is 4.9e-4 against the bound 6.7e-4
(K=15, delta=0.01), 1.2e-3 against 1.7e-3 (K=6), 2.6e-2 against 3.3e-2
(K=6, delta=0.2): valid and fairly tight.

Measured (`savings.py --group moons`, delta = 0.01, claim `>= .8 [BAD <= .6]`):

| theta, checkpoint spacing | runs healthy / broken | steps/run (eval) healthy / broken | steps healthy / broken |
|---|--:|--:|--:|
| baseline (BRIEF): E[acc] >= .9, bounds | 43.9 / 39.3 | 348 / 348 | 15,277 / 13,676 |
| .90, every 20 | 20.8 / 35.0 | 261 (39) / 321 (21) | 5,437 / 11,223 |
| .90, every 50 | 21.2 / 28.4 | 258 (21) / 310 (10) | 5,480 / 8,781 |
| .88, every 20 | 12.0 / 92.5 | 214 (39) / 324 (24) | 2,567 / 29,944 |

Why the gain is modest here: healthy moons runs are still improving at the
horizon (mean held-out accuracy 0.907 / 0.938 / 0.949 at steps 150 / 250 / 300),
so they cross any threshold the broken procedure cannot reach only late, and
certifying `acc >= .9` from at most 2000 noisy evaluations needs the true accuracy
to be a couple of points above it. 6% of healthy runs do not certify a hit at
theta = .9 and report `[0, 1]`, which is why 21 runs are needed rather than 11.
On the failing side, broken runs whose best accuracy comes within ~0.02 of theta
cannot be certified below it and report `up = 1`: 12% of broken runs at theta =
.9, 47% at theta = .88 (13.5% of broken runs reach a measured accuracy of .88),
and then the fail side needs 92 runs. Choose theta midway
between what healthy and broken procedures reach, not close to either.
`assumptions.py` also shows why you cannot shortcut this by assuming the
accuracy is monotone after the hit: it nearly is for healthy runs (largest later
drop 0.0125) but not for broken ones (0.121) -- the assumption fails on the runs
the test exists to catch. The full-batch training loss is monotone in 100% of
runs (descent lemma, checkable at run time), but it says nothing about held-out
accuracy at the horizon.

## 4. Prequential evaluation (online moons)

When every minibatch is fresh and is scored by the current weights *before* the
update, the minibatch losses are a free, unbiased evaluation of the iterates:
with `mu_i` the population accuracy of the weights that scored example i,
`X_i - mu_i` is a martingale difference sequence. The shared moons problem is
full-batch, so `streams.online_moons_stream` adds a streaming variant (minibatch
32, fresh data every step, 600 steps; lr 0.5 healthy, final accuracy 0.980; lr
0.01 broken, 0.861).

**What one run can certify.** Statements about its own iterates, for example
"the average accuracy of the iterates in block b is at least theta" (equivalently,
the accuracy of a uniformly random iterate from the block, the output that SGD
theory analyses). The means `mu_i` vary within the block, so a capital process
`prod(1 + lam (X_i - theta))` is *not* a supermartingale under "the block average
is <= theta"; the partial sums need not be below theta mid-block. What works:
the empirical-Bernstein factor `exp(lam (X_i - mu_i) - psi_E(lam) (X_i - Xhat)^2)`
with `psi_E(lam) = -log(1-lam) - lam`, `lam in [0, 1)`, has conditional
expectation <= 1 for any predictable `Xhat in [0, 1]` (Fan et al.; Howard et al.
2021, Thm 4), so at the *end* of the block
`M = exp(lam sum(X_i - theta) - psi_E V)` is at most that product whenever the
block average of `mu_i` is <= theta, and Markov gives `P(M >= K/delta, H) <= delta/K`.
The martingale has to be over individual examples, not per-step means: a
per-step mean is bounded in [0, 1] but varies on the scale 1/sqrt(32), and
treating it as a [0, 1] variable throws that factor away. Exact checks (E4): the
one-step factor over grids of mu, Xhat and the lambda grid (max 1.000000000000);
the block e-value with *adaptive* mu_i (a random function of the past),
enumerating all 2^10 outcomes of a 10-example block: `E[M 1{H}] <= 0.744`.

**How it relates to the procedure claim.** The certificate becomes the run's
probable interval (`PrequentialBlockReaches`, Lemma 2), exactly as in section 3.
For a *mean* claim no certificate is needed: the window average of the
prequential accuracies is an unbiased estimate of the window-average accuracy, so
it can be fed to the outer test as the run's value directly (bounded in [0, 1],
iid across runs). Evaluation noise then only adds variance.

Measured (`savings.py --group online`):

| claim | runs healthy / broken | steps/run (eval) | steps healthy / broken |
|---|--:|--:|--:|
| E[acc_T] >= .93, held-out 2000 at the end, bounds | 55.0 / 28.9 | 621 (21) | 34,115 / 17,911 |
| same, held-out 200 | 55.3 / 29.7 | 602 (2) | 33,295 / 17,882 |
| same, held-out 2000, variance (2 sd)^2 | 2.0 / 7.3 | 621 (21) | 1,242 / 4,532 |
| E[last-100-steps acc] >= .93, prequential, bounds | 56.5 / 28.2 | 600 (0) | 33,870 / 16,950 |
| same, prequential, variance | 2.0 / 7.1 | 600 (0) | 1,200 / 4,260 |
| P(block-50 acc >= .93 certified, prequential) >= .8 | 11.0 / 13.8 | 375 / 600 (0) | 4,130 / 8,280 |
| P(checkpoint acc >= .93 certified, held-out every 50) >= .8 | 11.0 / 13.0 | 408 (76) / 634 (34) | 4,491 / 8,245 |
| P(block-50 acc >= .95, prequential) >= .8 | 12.7 / 13.0 | 485 / 600 | 6,158 / 7,800 |
| P(acc >= .95, held-out every 50) >= .8 | 12.0 / 13.0 | 519 (85) / 620 (20) | 6,232 / 8,056 |

**When prequential beats a held-out set:** when the evaluation itself costs
something compared with training and you want to monitor often, which is
exactly what stopping runs early needs: held-out checks every 50 steps cost 76
of 408 steps per healthy run here, the prequential version costs nothing. Here
evaluation is cheap (a test point is 1/96 of a step), so the net saving is 8%; it
grows with the cost of evaluation (large eval sets, generation-based metrics,
RL rollouts). It does not reduce the number of runs: the between-run s.d. of the
prequential window mean is 0.0044 against 0.0043 for the held-out final
accuracy, and with bounds alone the floor sets the count anyway.

**When it is invalid:** any example the weights have already been trained on
(multi-epoch training, replay buffers, full-batch training as in `moons_mlp`) is
not a fresh evaluation, and its loss is biased low. Only the first pass over the
data qualifies. Large one-pass training (most LLM pretraining) is the natural
home for it; small multi-epoch training is not.

## 5. Error rates by simulation

`calibration.py`, budgets `failure_prob = miss_prob = 0.1`, claim `P(Y=1) >= .8`,
BAD `<= .6`; runs drawn from pools generated by the real within-run code, mixed
so that the truth sits exactly on a boundary. C2 and C3 use delta = 0.1 and
adversarial runs: runs with Y = 0 sit just below theta at every checkpoint (the
most likely to be falsely certified), runs with Y = 1 reach exactly theta at one
checkpoint only; C3's accuracies also oscillate by +-0.05 within each block.
C2/C3 outer tests are watched for 500 runs (past `n_max`) to exercise the
anytime property; 1000 tests per C2/C3 row, 2000 per C1 row.

| scenario | quantity (must be <= 0.1) | measured | undecided at cap |
|---|---|--:|--:|
| C1 linreg reach-.01, exact, BAD boundary | P(pass) | 0.046 | 0.003 |
| C1 same, OK boundary | P(fail) | 0.020 | 0.007 |
| C2 certified checkpoints, BAD boundary, slack = delta | P(pass) | 0.012 | 0.988 |
| C2 same, **no slack** (invalid in theory) | P(pass) | 0.089 | 0.911 |
| C2 OK boundary, slack = delta | P(fail) | 0.011 | 0.989 |
| C3 prequential blocks, BAD boundary, slack | P(pass) | 0.002 | 0.998 |
| C3 same, no slack | P(pass) | 0.047 | 0.953 |
| C3 OK boundary, slack | P(fail) | 0.011 | 0.989 |

Run-level error rates in the pools: P(lo > Y) = 0.070 for C2's adversarial
runs (bound delta = 0.1), 0.0007 for C3 (the empirical-Bernstein bound is
conservative); P(up < Y) = 0.0077 and 0. Dropping the slack multiplies the miss
rate by 7 (C2) and 20 (C3) on these adversarial laws: still under 0.1 here, but
E2 shows laws where it breaks validity outright. Most C2/C3 tests stay undecided
because these laws are built to be uninformative (every hard run reports
`[0, 1]`); in the package the fixed-n stage would decide them at `n_max`.

## Negative results

- **Nothing within a run lowers the run floor** (above). Claims that look like
  an order of magnitude fewer runs (linreg 142 -> 11) are claims that tolerate a
  larger fraction of bad seeds; at matched sensitivity the saving is the
  per-run factor only (6.8x on linreg).
- **Evaluation noise is nearly free for mean claims with bounds.** A 200-point
  held-out set needs the same number of runs as a 2000-point one (55.3 vs 55.0);
  only the eval cost changes. With a declared variance the declaration must cover
  the evaluation noise too, so small eval sets cost runs there. This also means
  adaptive evaluation inside a run (stop evaluating once the estimate is precise)
  buys little for mean claims; it matters for threshold statistics (section 3).
- **Prequential estimation for mean claims** saves only the evaluation cost
  (3.4% on online moons) and does not reduce the between-run variance.
- **Moons, with noisy evaluation and runs still improving at the horizon,** gains
  only 1.3x per run, and a threshold placed close to the broken procedure's reach
  makes the failing side worse than the baseline (29,944 vs 13,676 steps).
- **Final-iterate claims** cannot be stopped early with checked assumptions;
  the candidate trusted assumptions (stationarity after t0, monotone accuracy
  after the hit) are measured in `assumptions.py`, and the monotonicity one fails
  on broken runs.
- **Within-run tail averaging** reduces the between-run s.d. of linreg's
  statistic 3.2x (0.00113 for the final error, 0.00035 for the mean error over
  steps 401-800; iterate noise averages out), but with bounds the floor
  binds and with a variance declaration the count is already 2 runs. Not
  pursued.
- **MCMC** (`metropolis_mean`): none of the statistics here apply. There is no
  convergence event to stop at, no fresh-data stream to evaluate on, and a
  within-chain confidence sequence needs a mixing assumption that cannot be
  checked from one chain.

## API sketch

A test function that is a generator yields per-step observations; the framework
consumes them with a run statistic, `close()`s the generator as soon as the
statistic's interval is final (the user's `finally` / context managers run), and
feeds `[lo, up]` to the outer test. Nothing is framework-specific: the yields are
floats or small objects.

```python
from pytest_stochastic import stochastic_test, runs

# Known solution: the metric is exact, nothing new is trusted.
@stochastic_test(
    expected=0.8, atol=0.1, side="greater", miss_prob=0.01,
    run_statistic=runs.reaches(below=0.01, by_step=200),   # Y = 1{metric <= .01 by step 200}
)
def test_sgd_finds_w_star(rng):
    w = np.zeros(d)
    for step in range(200):
        w = sgd_step(w, rng)
        yield rel_dist(w, w_star)          # stops here at the first hit

# Other statistics for exactly observed metrics:
#   runs.hitting_time(below=0.01, cap=400)             Y = min(tau, cap)/cap, bounds (0, 1) implied
#   runs.reaches_and_stays(below=0.01, stay_below=0.02, steps=100, by_step=400)
#   runs.best(stop_below=0.01, horizon=800)            Y = best iterate, may combine with variance=
#   runs.final(horizon=800)                            today's behaviour (the default)

# Noisy metric: yield a scorer of fresh examples; the run certifies its own claim.
@stochastic_test(expected=0.8, atol=0.1, side="greater",
                 run_statistic=runs.certified_reaches(above=0.9, checkpoints=6, delta=0.01))
def test_mlp_reaches_90(rng):
    model = init(rng)
    for k in range(6):
        model = train(model, steps=50)
        yield runs.Checkpoint(lambda n, m=model: correct(m, sample(n, rng)))  # 0/1 array of n

# One-pass streaming training: score each batch before the update.
@stochastic_test(expected=0.8, atol=0.1, side="greater",
                 run_statistic=runs.prequential_reaches(above=0.93, block=50, delta=0.01))
def test_online_training(rng):
    for x, y in stream(rng, steps=600):
        yield runs.Prequential(correct(model, x, y))   # scored BEFORE the update
        model = update(model, x, y)
```

The verbose report would show runs and steps (`n=11 runs, 1418/8800 steps`). The
statistic's `delta` would default to a small share of `miss_prob` (here 0.01), and
the fixed-n fallback at `n_max` would be sized for `tol - delta`.

## Reproducing

From the repository root:

```sh
uv run python research/efficiency/within_run/streams.py            # linreg stream == problems.LinRegSGD
uv run python research/efficiency/within_run/exact_checks.py       # E1-E4          (out/exact_checks.txt)
uv run python research/efficiency/within_run/savings.py --group linreg --trials 20   # ~4 min (out/savings_linreg.txt)
uv run python research/efficiency/within_run/savings.py --group moons --trials 20    # ~1 min (out/savings_moons.txt)
uv run python research/efficiency/within_run/savings.py --group online --trials 20   # ~5 min (out/savings_online.txt)
uv run python research/efficiency/within_run/calibration.py --tests 2000 --pool 3000 # ~8 min (out/calibration.txt)
uv run python research/efficiency/within_run/assumptions.py        # diagnostics (out/assumptions.txt)
```

Files: `core.py` (interval test, exact statistics, driver), `certify.py`
(certified and prequential statistics), `streams.py` (generator versions of the
problems), and the scripts above.
