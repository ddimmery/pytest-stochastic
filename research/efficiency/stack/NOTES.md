# Stacking levers that don't depend on the function under test

This follow-up uses only levers that work the same way whatever the test
function is. Each one uses nothing but the claim, the declarations and the
stream of run outcomes. Nothing here needs a convergence certificate, a
correlated proxy or knowledge of the procedure's internals.

Scripts (run from the repo root):

```
uv run python research/efficiency/stack/stack.py --trials 100   # ~10 s  -> stack.out
uv run python research/efficiency/stack/monitor.py             # ~25 s  -> monitor.out
```

Both reuse the `limits` thread's harness. `lib.decide` mirrors
`SequentialTest`, and outcomes are bootstrapped from the pools of 600–1000
real runs per problem in `limits/pools.npz`.

## 1. Levers on a per-commit test, stacked (`stack.py`)

The levers are cumulative: each row adds one to the row above.

| Lever | What it costs |
|---|---|
| **A1** 90% of the betting prior on the largest bet, plus a Cantelli family when a variance is declared | Nothing; the claim and guarantees are unchanged. Opt-in, because high-variance outcomes cost more: Bernoulli(0.95) 97 → 113 runs. |
| **B** `miss_prob` = 0.1 per CI run, with a fresh seed every run | Each run may miss a bug 10% of the time. A bug that stays in the code survives *k* CI runs with probability ≤ 0.1^*k*: 1% after two runs, 0.1% after three. CI runs are independent when seeds are fresh, which is the default `seed=None`. |
| **C** clip the statistic in the test code at 10 tolerances beyond `expected` | The claim is about the clipped mean. A pass rules out collapse rates of about 30% and up, instead of about 10%. |
| **D** declared (tuned) variance, (2 sd)² | A trusted assumption. It must also hold for *broken* code. |

Healthy runs to a pass, and the cumulative factor against today:

| | Moons MLP | Linear regression | Metropolis sampler | Battery of 9 Beta outcome laws (min / median / max factor) |
|---|--:|--:|--:|--:|
| Today | 44.0 | 141.9 | 78.7 | 1.0 |
| + A1 | 39.6 (1.1×) | 126.8 (1.1×) | 70.4 (1.1×) | 1.1 / 1.1 / 1.1 |
| + B | 20.3 (2.2×) | 64.6 (2.2×) | 36.3 (2.2×) | 2.2 / 2.2 / 2.2 |
| + C | 7.0 (6.2×) | 7.0 (20×) | 11.7 (6.7×) | 5.9 / 6.2 / 6.5 |
| + D | 2.0 (22×) | 1.0 (142×) | 2.4 (33×) | 10.7 / 21 / 52 |

The battery holds outcome means 0.93, 0.95 and 0.97 crossed with standard
deviations 0.005, 0.02 and 0.04, against the claim "E ≥ 0.90 ± 0.03". The
factors for A1, B and C are nearly constant across problems and outcome laws.
That is expected: with bounds only, the run count is about
ln(1/`miss_prob`)/*r*, where *r* is the smallest collapse rate a pass must
rule out. It depends on the claim, not on the function. Linear regression
gains more from C because its unclipped statistic lives at 0.3% of its
declared range.

Every verdict was correct on the shared problems and the Beta battery,
healthy and broken. The two Bernoulli cases (each run either succeeds or
collapses to 0) show what C and D give up:

- **C:** a procedure that collapses on 20% of seeds (mean 0.80, broken) passes
  100% of the time once clipped at 0.6. 20% is below the 31% the clipped claim
  can see, so the verdict is right for the clipped claim and wrong for the
  original one.
- **D:** a variance tuned on a healthy Bernoulli(0.99) procedure, applied to
  the broken one, gives a 26% false-pass rate against a 10% budget. The
  assumption failed on the broken code.

### Other multipliers (measured by the throughput thread)

- **Several claims sharing one run** (accuracy, Brier score, loss, weight norm
  on moons): 2.2× healthy, 3.0–3.3× broken. Each claim keeps its guarantee.
- **Parallel replicates read in seed order:** the verdict is unchanged, and
  the wall time is divided by the number of workers, up to the run count.

## 2. Monitoring across commits instead of certifying each (`monitor.py`)

A per-commit pass certificate is what costs ~ln(1/`miss_prob`)/*r* runs.
Detecting a bug is cheaper, and it can be spread over commits.

In monitoring mode each commit contributes *k* runs to one e-detector per
test, which watches the whole history for evidence against OK.

**Why it is valid.** Under OK, every run's conditional mean is on the OK side
of the claim. Commits may differ from one another arbitrarily: a benign change
that moves accuracy from 0.95 to 0.92 is still OK. The betting factor
1 + λy has expectation at most 1 under that condition, whatever the
distribution, so for each start index *j* and bet λ the weighted product is a
non-negative supermartingale. Ville's inequality and a union bound over
starts and bets give

    P(false alarm within N runs) <= N * alpha.

With α = 1e-8 per run, 1e5 runs of project history raise a false alarm with
probability at most 1e-3. The detector keeps, per bet, the CUSUM recursion
log C ← max(log C, 0) + log(1 + λy), and alarms when the largest
log w_λ + log C_λ crosses log(1/α). Its state is a dozen floats per test,
carried between CI runs.

**Measured**, with 50 healthy commits followed by the broken variant. Healthy
commits drift at random towards the threshold, but stay OK. 200 histories:

| Problem | Runs per commit | Fewer runs per commit than certifying | Detection delay, commits (median / 90%) | False alarms |
|---|--:|--:|--:|--:|
| Moons MLP | 1 / 2 / 4 | 44× / 22× / 11× | 36 / 18 / 9 (90%: 39 / 19 / 10) | 0 / 200 |
| Linear regression | 1 / 2 / 4 | 142× / 71× / 35× | 19 / 10 / 5 | 0 / 200 |
| Metropolis sampler | 1 / 2 / 4 | 79× / 39× / 20× | 168 / 84 / 42 | 0 / 200 |

The delay in *runs* is about what today's test spends to fail the broken
variant (moons ~36, linear regression ~19, sampler ~170). Monitoring moves
the cost of a pass certificate onto the time it takes to detect a bug.

**Validity check** at a measurable level: α = 1e-3, 200 runs per history, and
every run drawn from the two-point law exactly on the OK boundary (the
hardest case for betting). The bound is 0.2. Measured false-alarm rates were
0.023 for moons, 0.075 for linear regression and 0.048 for the sampler, over
2000 histories each.

**What it gives up:**

- There is no per-commit pass certificate. "No alarm yet" is not "certified
  OK".
- A bug is caught some commits after it lands. The detector's change-point
  estimate (the start *j* of the winning product) narrows down where to
  bisect.
- A bug fixed before detection goes unnoticed.
- It needs state kept between CI runs. Losing the state is safe: restarting
  the detector only delays detection.
- A full certifying run can still be scheduled, say nightly or before a
  release.

**Not done here:**

- The tolerance-rule agreement that `SequentialTest` requires before failing.
- Two-sided claims use one detector per side, at α/2 each.
- Stopping rules for undecided indifference-zone commits.
