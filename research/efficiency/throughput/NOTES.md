# Throughput: getting the same replicates faster

Thread scope: wall-time levers that leave the number of replicates N (roughly)
unchanged and change how fast they are obtained: vectorised replicates,
round planning under parallel capacity, process/thread pools, sharing one
replicate between several claims, and caching replicates across CI runs.

**The short answer.** Nothing here gets below the replicate floors in BRIEF.md.
What changes is wall time. With parallel capacity of at least N, wall time is
about one replicate. The verdict and n stay identical to the serial test for
the same seed. Measured: 33x on a latency-bound replicate with 64 in flight
(ideal 45x). Simulated for the bounds-only healthy cases: 39-47x with 64-way
capacity, and 44x / 142x / 79x (moons / linreg / MCMC) when a planned first
round fits in the capacity. On one CPU core, vectorising with numpy
gives 1.2-14x, and only for replicates that are dominated by interpreter
overhead. The moons MLP is compute-bound and gains at most 1.4x.
Several claims sharing one replicate save 2.2-3.3x on a 4-claim moons suite.
A cache hit saves the whole test, but caching gives up the fresh draw on
every CI run.

All scripts are in this directory. Their outputs are in `results/`.
Run them from the repo root with `uv run python research/efficiency/throughput/<script>`.

| script | what | time |
|---|---|---|
| `batched.py` | batched problems; equality to unbatched; per-replicate time vs K | ~1 min |
| `streams.py` | N for 30 seeds per case (writes `results/streams.json`) | ~2 min |
| `rounds.py` | earliest verdicts, rounds/waste under capacity, planned schedules | ~2 min |
| `timing.py` | measured wall time of whole tests: serial / batched / pool | ~1.5 min, 2 cores |
| `latency.py` | latency-bound replicates on a thread pool, W = 8, 64 | ~25 s, ~no CPU |
| `multiclaim.py` | 4 claims on one moons run; error rates of the multi-claim runner | ~1 min |
| `cache_demo.py` | simulated CI history with a replicate cache | ~3 s |
| `check_engine.py` | reproducibility across 8 sources; error-deferral rule | ~2 s |

The prototype runner is `engine.py`. It has one loop, `run_claims`, which takes
any *source* of replicate rows (serial, batched, pool, cached) and runs one
unchanged `SequentialTest` per claim.

Timings were taken on a shared 4-core machine with load average 3-6 from
the other threads, one BLAS thread per process. Ratios between columns of the
same run are meaningful. Absolute times drift by about 30% between runs:
moons serial measured 15.6 ms/replicate in one run and 19.9 ms in another.

---

## 0. The design rule everything rests on: per-replicate seed streams

`runtime.run_test` passes one `Generator` to every call, so replicate i depends
on how much randomness calls 0..i-1 consumed. That rules out batching,
parallelism and caching. All of them need

> replicate i is computed from `SeedSequence(seed, spawn_key=(i,))` (the same
> stream as `SeedSequence(seed).spawn(N)[i]`) and from nothing else.

With this rule the value of replicate i does not depend on whether it was
computed alone, in a batch of K, on worker 5, or last week (cached). The
sequential test consumes values **in index order, sample by sample**, so
the verdict and n are exactly those of the serial test on the same stream.
This holds whatever the batch sizes, worker count, completion order or
schedule. A failing replicate can also be rerun on its own from `(seed, i)`.
Constructing one generator costs 11 µs, which is negligible for expensive
replicates.

**Validity.** Nothing new is assumed. Replicates are i.i.d. because their seed
streams are independent; that is SeedSequence's design guarantee, and it is
*trusted* as it is today. The stopping rule is the existing one, applied to
the same i.i.d. sequence, so the existing supermartingale and Ville argument
carries over verbatim. The schedule decides only how many replicates beyond
the stopping point get computed. Those are never examined, so the schedule
cannot change the verdict, *even if it depends on the data seen so far*.
**Evidence:** `check_engine.py` runs 40 seeds through 8 sources: serial,
batches of 1/3/8/64, a planned first round, a 2-process pool and an 8-thread
pool. Verdict and n are identical in every case. `timing.py` asserts the same
for the three shared problems, unbatched serial vs batched vs pool, 3 seeds
each. No new error-rate simulation is needed for this part, because the
verdicts are equal to the serial test's on the same stream. The multi-claim
runner does get one, in section 4.

**Error rule.** `runtime.py` ignores a problem (exception, `pytest.fail/skip`,
non-finite value, out-of-bounds value) in a replicate beyond the stopping
point and holds back one before it until earlier samples have been examined.
The runner keeps this rule by index. If a batched call raises, the batch is
recomputed one replicate at a time to find the first failing index; the
values are identical by the seeding rule. A pool returns exceptions as values
tagged with their index. `check_engine.py` verifies the rule for all 8
sources, with errors at indices 0, N-1, N and N+5, both as exceptions and as
bounds violations.

**Cost.** For a given seed, the values differ from today's single-stream scheme.
Reported seeds would have to say which scheme they use. I would switch only
tests that opt into batching, workers or a cache, and keep the shared
generator for cheap tests, where 11 µs per sample is noticeable.

---

## 1. Vectorised replicates (the vmap pattern)

`batched.py` gives `moons_batch`, `linreg_batch` and `metropolis_batch`. Each
takes a list of K per-replicate generators, makes each replicate's draws in
exactly the order `Problem.run` makes them, and trains all K as one array
program: batched matmuls over a leading K axis for the MLP and SGD, and
`np.where` over K chains for Metropolis.

**Independence and equality in distribution.** These hold by construction:
replicate k reads only its own generator, and nothing reduces across the K
axis. `check_equivalence` compares batched replicate k with
`Problem.run(replicate_rng(seed, k))` for 64 seeds. Moons and Metropolis are
bitwise identical. Linreg differs by at most 1.1e-16, the rounding of the
batched matmul (`results/batched.txt`). The general risk lies in user code,
not in this framework. Batch-norm over the K axis, a shared data-loader
state or a framework-global RNG would couple replicates. A cheap *checked*
safeguard: in tune mode, or on the first round, compare `f(rngs)[k]` with
`f([rngs[k]])[0]` for a few k. That catches cross-replicate coupling, which
is otherwise a trusted assumption.

**Measured time per replicate on one core** (`results/batched.txt`, ms; speed-up vs unbatched in parentheses):

| problem | unbatched | K=1 | K=8 | K=64 | K=256 |
|---|--:|--:|--:|--:|--:|
| moons_mlp | 19.9 | 22.8 (0.9) | 16.6 (1.2) | 23.6 (0.8) | 26.4 (0.8) |
| linreg_sgd | 19.5 | 18.3 (1.1) | 4.0 (4.9) | 3.4 (5.7) | 3.8 (5.1) |
| metropolis_mean | 9.9 | 71.5 (0.1) | 8.5 (1.2) | 1.4 (6.9) | 0.86 (11.5) |

In the lower-load run the best speed-ups were 1.4x (moons, K=4), 5.6x
(linreg, K=16-32) and 13.9x (MCMC, K=256). Fitting T(K) = c0 + c1 K to the
batch-call times explains the spread. Moons is compute-bound: c0 is about 6 ms
of overhead against c1 of about 10 ms of tanh and matmul per replicate, and
beyond K of about 8 the arrays fall out of cache. Linreg has c0 about 8 ms and
c1 about 3 ms. Metropolis is entirely interpreter overhead: c0 is about 55-70 ms
and c1 about 0.3 ms. That is why K=1 is 6-7x *slower* than the scalar loop and
K=256 is 11-14x faster.

**Reading.** Vectorising pays off by the factor (overhead + per-replicate
work) / per-replicate work. On a CPU with numpy that factor is 1-15. On an
accelerator with a small model, which is the common case for unit-test-sized
training runs, the per-replicate work fills a fraction of the device. A step
for K models then costs about the same as for one until the device saturates,
so the factor approaches K. I could not measure a GPU here. `latency.py` is the
stand-in for "a round of K costs about one replicate": see section 3.

**Rounds vs waste.** With K replicates per call and the verdict at N:
rounds = ceil(N/K), and waste = K·ceil(N/K) − N replicates computed past
the stopping point. That is K/2 on average for N ≫ K, and up to K−1 when
N < K. Waste costs compute, not wall time, as long as a round of K costs
no more than a round of fewer. When rounds have real per-replicate cost,
which is the CPU case above, K=64 for moons is *slower* than serial: 0.7x in
`timing.py`, because 20 of the 64 replicates are wasted and there is no
vectorisation gain. A planned first round fixes most of this (section 2).
Evaluating the e-process only at round ends instead of at the first crossing
would also be valid, since Ville's bound is time-uniform. It saves nothing
in rounds and makes the verdict depend on K, so the runner keeps
first-crossing.

---

## 2. Round planning

With parallel capacity K, wall time is rounds × (time of one round), so
**rounds, not replicates**, are what to minimise.

**Earliest possible verdict.** The e-processes start at 1 and their per-sample
factors are bounded, so there is a smallest n at which a pass can be certified
at all. That n comes from feeding the test a constant stream at the most
favourable value. The analogous n for a fail uses the least favourable
value. `rounds.py` reports n_pass\* and n_fail\*, and also n(x̂), the n at
which a pass is certified if every replicate equals the pilot mean (20
healthy "tune-mode" runs).

| problem | declaration | n_pass\* | n_fail\* | n(x̂) | N healthy | N broken |
|---|---|--:|--:|--:|--:|--:|
| moons_mlp | bounds | 31 | 9 | 42 | 43.8 | 37.7 |
| moons_mlp | var=(2sd)² | 3 | 4 | 4 | 4.1 | 18.3 |
| linreg_sgd | bounds | 130 | 6 | 140 | 141.7 | 19.5 |
| linreg_sgd | var=(2sd)² | 2 | 3 | 2 | 2.0 | 5.4 |
| metropolis_mean | bounds | 77 | 30 | 77 | 78.7 | 174.5 |
| metropolis_mean | var=(2sd)² | 6 | 4 | 6 | 6.0 | 10.2 |

Two observations. First, N is nearly deterministic: across 30 seeds, moons
healthy spans 42-46, linreg 141-143 and MCMC 77-81 (`streams.py`). The data
decide N through their mean and spread, and those are stable. Second, n(x̂)
from a 20-run pilot predicts N within 1-4%. So one round is easy to plan.

**Validity.** Any schedule leaves the verdict unchanged, by section 0. That
includes data-dependent ones that bootstrap the values seen so far, and ones
built on stale tune statistics. Planning is therefore free of statistical
cost. A wrong plan costs rounds or waste, never error probability. The
statistics used for planning need no guarantee at all. They are not
declarations.

**Hard capacity K** (a round of at most K costs one replicate's wall time):
rounds = ceil(N/K) whatever the plan. Planning only trims waste: for moons
at K=64, a first round of min(K, 1.1·n(x̂)) = 47 computes 1.07N instead of
1.46N. Mean rounds over 30 seeds (`results/rounds.txt`):

| case | N | K=1 | K=8 | K=64 | wall speed-up at K=8 / 64 |
|---|--:|--:|--:|--:|--:|
| moons healthy, bounds | 43.8 | 43.8 | 6.0 | 1.0 | 7.3x / 44x |
| moons broken, bounds | 37.7 | 37.7 | 5.1 | 1.0 | 7.3x / 38x |
| moons healthy, var | 4.1 | 4.1 | 1.0 | 1.0 | 4.1x / 4.1x |
| moons broken, var | 18.3 | 18.3 | 2.8 | 1.0 | 6.5x / 18x |
| linreg healthy, bounds | 141.7 | 141.7 | 18.0 | 3.0 | 7.9x / 47x |
| linreg broken, bounds | 19.5 | 19.5 | 3.0 | 1.0 | 6.5x / 20x |
| linreg healthy / broken, var | 2.0 / 5.4 | | 1.0 / 1.0 | 1.0 / 1.0 | 2x / 5.4x |
| MCMC healthy, bounds | 78.7 | 78.7 | 10.0 | 2.0 | 7.8x / 39x |
| MCMC broken, bounds | 174.5 | 174.5 | 22.0 | 3.0 | 7.9x / 58x |
| MCMC healthy / broken, var | 6.0 / 10.2 | | 1.0 / 2.0 | 1.0 / 1.0 | 6x / 10x |

**Elastic capacity** (any round size, pay per replicate: a cloud or cluster
queue). Mean rounds, P(one round), and replicates computed / N:

| schedule | healthy cases | broken cases |
|---|---|---|
| doubling from min(n_pass\*, n_fail\*) | 1-6 rounds, 1.0-1.6 N | 3-4 rounds, 1.2-1.8 N |
| bootstrap 90% quantile of remaining N (pilot, then observed) | 1.0-1.7 rounds, P(1) as low as 0.30 | 1-3.4 rounds |
| **1.1 · n(x̂), then bootstrap ×1.1** | **1 round in 180/180 runs, 1.07-1.5 N** | 1-3 rounds, 1.06-7.9 N |

The data-free rule "first round = 1.1 × n(pilot mean)" decides every healthy
case in one round. Its overshoot is 7-10% when N is large and up to +1
replicate when N is 2-6. The bare bootstrap quantile undershoots: a
20-value pilot understates the spread, so N lands just past the plan
(moons: P(1 round) = 0.37). Hence the 10% margin. Broken code is planned
for with healthy statistics, so it either stops early inside the first round
(linreg: fails at 20 of a planned 154, so 7.9N computed but still one
round) or needs 2-3 rounds (MCMC broken: 175 vs a planned 85). Paying
extra compute when the code is broken, which should be rare in CI, is the
right trade.

**Measured whole-test wall time on CPU** (`results/timing.txt`, bounds, 3
seeds, speed-up vs unbatched serial):

| problem | N | K=8 | K=64 | planned (1.1·n(x̂), then 8) | pool, W=2 |
|---|--:|--:|--:|--:|--:|
| moons healthy | 43.7 | 1.2x | 0.7x | 0.9x | 1.7x |
| moons broken | 39.0 | 1.2x | 0.6x | 0.9x | 1.6x |
| linreg healthy | 141.7 | 4.4x | 3.6x | 4.3x | 1.6x |
| linreg broken | 19.0 | 3.5x | 1.4x | 0.6x | 1.4x |
| MCMC healthy | 80.3 | 1.2x | 4.3x | 7.7x | 1.8x |
| MCMC broken | 174.3 | 1.2x | 6.3x | 1.9x | 1.0x |

These are one-core numbers, where rounds have a real per-replicate cost.
Large rounds pay off when overhead dominates (MCMC), and the waste from a
first round planned for a pass hurts when broken code fails early (linreg).
The table is the reason the schedule should be a pluggable cost trade-off
rather than a single rule.

---

## 3. Process / thread pools for functions that cannot be vectorised

`PoolSource` keeps W replicates in flight: the main process plus W−1
workers. Any `concurrent.futures.Executor` works: processes, threads, or a
cluster or Ray executor. Results are consumed strictly in index order, and a
later replicate that finishes first waits in its future. The window is topped
up only after the runner has examined what has arrived, so nothing new starts
once the test has stopped. Futures still pending are cancelled, and the ones
already running are counted as waste.

**Measured.**
- CPU-bound replicates (unbatched problems), 2 processes (main + 1 worker)
  against serial: 1.6-1.8x for moons, linreg and MCMC healthy. Under load
  from the other threads the second process sometimes got no core (MCMC
  broken 1.0x; an earlier, more loaded run gave 0.8-1.5x). Starting a pool per
  test costs about 0.03-0.06 s. A pool shared by the session avoids it.
- Latency-bound replicates (`latency.py`: 0.2 s sleep plus a moons-like
  draw, thread pool): with W=8, 7.5x for a pass at N=45 and 6.8x for a fail
  at N=34 (ideal ≈ N/ceil(N/8) = 7.5 and 6.8). With W=64, **33x and 26x**
  (ideal 45 and 34). The verdict took 1.3-1.4 replicate latencies of wall
  time, and computed/N was 1.4 and 1.9 (waste = the rest of the window).
  This is the "GPU with headroom or cluster" regime, and the
  orders-of-magnitude lever this thread offers.

**Reproducibility** is exact: the same (seed, i) gives the same value on any
worker, and `check_engine.py` checks 2 processes and 8 threads. **The error
rule** carries over through index-tagged exceptions. Two things need care in a
real implementation:
- A worker *crash* (segfault, OOM) breaks the whole process pool. Treat it as
  an error at the lowest index not yet consumed, restart the pool, and
  recompute any pending indices below the stopping point. Their values are
  reproducible, so this changes nothing.
- Speculative replicates still running when the test stops must be
  *killed*, not just abandoned, when one replicate takes hours.
  `ProcessPoolExecutor` cannot cancel running tasks. It needs a subprocess
  per replicate or a killable executor.

**pytest-xdist.** Within-test workers multiply with xdist's workers. Default
`workers="auto"` to `cpu_count // PYTEST_XDIST_WORKER_COUNT`
(`engine.auto_workers`), and set BLAS threads to 1 in workers. Seeds do not
depend on which xdist worker runs a test, because the root seed is per test
and replicate streams derive from it, so xdist does not affect
reproducibility. xdist schedules whole tests, so one long stochastic test
remains a straggler on one xdist worker. Splitting a single test's replicates
across xdist workers would need a shared executor, such as a session-level
pool or an external cluster, rather than xdist itself.

---

## 4. Amortisation: several claims on one replicate

A training run yields several statistics: accuracy, calibration, final loss,
weight norm, loss-curve features. `run_claims` lets the test function return
a vector, with one statistic per claim and one `SequentialTest` per claim.
Replicates are drawn until every claim is decided, optionally stopping at
the first failure.

**Validity.** Claim j's decision is a function of column j of the stream
only. That column is i.i.d. from claim j's marginal distribution, whatever
the other columns are and however they correlate. Its stopping time is its
own: drawing further replicates for other claims does not touch its frozen
verdict. So **each claim's marginal guarantee holds unchanged**. Under the
same seed the verdict is identical to running the claim alone:
`multiclaim.py` checks 400 trials × 4 claims, 0 mismatches. Joint guarantees
follow:
- The test fails if any claim fails, so P(fail | all OK) ≤ Σ_j α_j. That is
  a union bound, and the runner splits `failure_prob` as α/J. For a passing
  test this split is free: accuracy N = 43.8 at both 1e-8 and 1e-8/4,
  because a pass never needs evidence against OK.
- The test passes only if every claim passes, so P(pass | claim j BAD) ≤ β_j.
  **No union bound is needed for misses.**
- Nothing is assumed about dependence between claims.

**Error-rate simulation** (`multiclaim.py` part 2: 4 correlated [0, 1]
outputs, failure_prob = miss_prob = 0.1 per claim, 1000 trials each).
At the OK boundary, each claim fails 2.4-3.0% of the time (budget 10%) and
any claim fails 9.8% (union budget 40%). With one claim at its BAD boundary,
that claim passes 2.4% (claim 0) or 4.2% (claim 2) of the time (budget 10%).
With every claim at a BAD boundary, the whole test passes 0%.

**Savings on moons** (`multiclaim.py` part 1, 20 seeds). The claims are
accuracy ≥ 0.90, test Brier ≤ 0.08, final train loss ≤ 0.25 and weight
norm ≤ 12, all bounds-only, failure_prob 1e-8/4 and miss_prob 1e-2:

| variant | N per claim (acc / Brier / loss / norm) | 4 separate tests | shared | shared, stop at 1st failure |
|---|---|--:|--:|--:|
| healthy | 44.0 / 59.8 / 18.5 / 7.9 | 130.2 | 59.8 (2.2x) | 59.8 (2.2x) |
| broken | 40.3 / 45.2 / 41.9 / 6.7 | 134.1 | 45.2 (3.0x) | 40.2 (3.3x) |

The cost of the suite is the slowest claim, not the sum. For J claims of
similar difficulty the saving approaches J. Adding a cheap claim to an
existing expensive test costs nothing.

---

## 5. Caching replicates across CI runs

`CachedSource` serves `(fingerprint, seed, i)` from a store and computes only
the misses. The root seed is derived from the fingerprint: new code gives a
new seed, the same code gives cache hits. Without that, the default random
seed per run would never hit. Simulated history (`results/cache.txt`):

| run | verdict | n | computed | from cache | wall |
|---|---|--:|--:|--:|--:|
| 1. first run | PASS | 45 | 48 | 0 | 0.62 s |
| 2. unchanged code | PASS | 45 | 0 | 48 | 0.000 s |
| 3. stricter claim (miss_prob 1e-3) | PASS | 64 | 16 | 48 | 0.20 s |
| 4. bug in a helper the key does not cover | **PASS (wrong)** | 45 | 0 | 64 | 0.000 s |
| 5. same bug, helper in the key | FAIL | 38 | 40 | 0 | 0.51 s |

**What it preserves.** A cache hit returns exactly the verdict a rerun with the
same seed would give. The per-run guarantees (≤ α, ≤ β) are untouched,
provided the fingerprint covers *everything* replicate values depend on: the
code under test and its helpers, data files, library versions, hardware and
nondeterministic kernels. Replicates, not verdicts, are cached, so changing
the claim (run 3) or adding a claim on the same statistic reuses them and
extends the stream. That is valid, because it is the serial test on the
same stream.

**What it does not preserve.**
1. *Freshness.* With a random seed per run, a broken procedure that slips
   through (probability ≤ β) is caught on a later CI run with probability
   1 − β each time. With a cache, the false pass persists until the code
   changes. Symmetrically, a false failure persists too, which is arguably
   good: it is reproducible.
2. *Completeness of the key.* This is a trusted assumption that can't be
   checked at run time. Run 4 shows the failure mode: a stale replicate set
   certifies broken code. Automatic fingerprints (hashing the test function's
   source) miss helpers. The key should be explicit and coarse, for example
   the git tree hash of `src/` plus the lockfile plus the platform.
3. *Never select on outcomes.* Re-drawing failed tests with new seeds while
   keeping cached passes is "rerun until it passes", and it voids β.

The honest framing: caching is "skip the test when nothing it depends on
changed", in the style of testmon. It is worth doing for hour-long
replicates, but it is a CI-policy decision, not a statistical improvement.

---

## Negative and limited results

- **No reduction in N.** Every lever here leaves the number of replicates
  untouched, apart from sharing them between claims. The bounds-only floors
  of BRIEF.md (38 for moons) still apply to replicates. Only wall time moves,
  and only with hardware parallelism.
- **CPU vectorisation of a compute-bound model gains little:** moons 0.8-1.4x.
  The orders-of-magnitude case, a small model on an accelerator, is argued
  from a cost model and a latency-bound stand-in, not measured on a GPU.
- **Bootstrap planning from a small pilot undershoots.** It needs a margin.
  The simple rule 1.1·n(pilot mean) does better than the 90% bootstrap
  quantile.
- Mixture weights: the pass e-process loses ln 2 by putting half its prior
  on the cap bet (moons: 44 vs the 38-39 floor). A tune-informed,
  pre-registered single bet would recover about 10% of replicates. That is an
  e-process design question for another thread, not a throughput lever.

---

## API sketch

The test function's signature says how it produces replicates, as `rng`
detection does today:

```python
# 1. Vectorised: takes `rngs` (K per-replicate generators), returns K values.
@stochastic_test(expected=0.90, atol=0.03, bounds=(0, 1), side="greater",
                 failure_prob=1e-8, miss_prob=1e-2,
                 batch=64)            # most replicates per call (device capacity)
def test_training(rngs):
    keys = jnp.stack([jax.random.PRNGKey(r.integers(2**32)) for r in rngs])
    return jax.vmap(train_and_score)(keys)          # shape (K,)

# 2. Parallel, for functions that can't be vectorised.
@stochastic_test(..., workers="auto")    # or workers=8, or executor=my_executor
def test_training(rng):
    return train_and_score(rng)          # must be picklable for processes

# 3. Several claims on one replicate.
@stochastic_test.claims(
    accuracy=dict(expected=0.90, atol=0.03, bounds=(0, 1), side="greater"),
    brier=dict(expected=0.08, atol=0.02, bounds=(0, 1), side="less"),
    failure_prob=1e-8,                   # family-wise; split across claims
    miss_prob=1e-2,                      # per claim; the pass verdict needs no split
)
def test_training(rng):
    model = train(rng)
    return {"accuracy": accuracy(model, rng), "brier": brier(model, rng)}

# 4. Replicate cache (opt-in, CI policy).
@stochastic_test(..., cache_key=lambda: (git_tree_hash("src"), lockfile_hash()))
```

Shared options:
- `first_batch="plan"` (default when `batch` or `workers` is set) sizes round 1
  as 1.1 × n(mean) from the tune-mode profile, capped by capacity. Tune mode
  would store the mean next to the variance UCB.
- `--stochastic-tune` also checks vectorised functions for cross-replicate
  coupling: `f(rngs)[k] == f([rngs[k]])[0]`.
- Reports gain `rounds=` and `computed=`, for example
  `[sequential, n=44/5081, rounds=1, computed=47]`.
- The failure message names the replicate scheme and the index of a failing
  replicate, so it can be rerun alone.

Internally all four are the same loop, `engine.run_claims`, over a source of
rows: serial, batched, pool or cached. The loop holds one unchanged
`SequentialTest` per claim, so the existing exact checks in
`tests/test_sequential.py` and the calibration in `tests/test_calibration.py`
continue to cover the statistics. The new code needs only the
reproducibility and deferral checks of `check_engine.py`.
