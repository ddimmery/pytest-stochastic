# Efficiency investigation: shared brief

## Goal

Find ways to cut the *wall-clock time* of stochastic tests whose samples are
expensive -- canonically, "training this model converges to the known
correct solution", where one sample is one full training run -- by orders
of magnitude, **without giving up validity**. Ideas must be general
(framework-agnostic; an MCMC sampler or an iterative solver should plug in
as easily as a neural net), not tied to a specific NN library.

## What "valid" means here

`@stochastic_test` promises, whenever the declared properties hold,
P(fail | OK) <= failure_prob and P(pass | BAD) <= miss_prob, with OK/BAD as
in `docs/guide/sequential.md`, under continuous monitoring. A proposal must
say precisely:

1. what it assumes, and whether each assumption is *checked at run time*
   (like `bounds`) or *trusted* (like `variance`);
2. why the guarantees hold (which process is a test supermartingale under
   which null, or which union bound / estimator unbiasedness argument);
3. evidence: exact checks of `E[exp g] <= 1` where applicable (as in
   `tests/test_sequential.py`) and seeded simulations of the end-to-end
   error rates at budgets large enough to measure (e.g. miss_prob = 0.1).

## Read first

`CLAUDE.md`, the module docstring of `src/pytest_stochastic/sequential.py`,
`docs/guide/sequential.md`, `docs/guide/ml-training.md`,
`examples/test_training.py`, `src/pytest_stochastic/runtime.py`
(`run_test`).

## Shared harness

`research/efficiency/problems.py` defines three problems with a common
`Trace` interface (checkpointed metric, loss curve, auxiliaries with known
means, extras, cost in procedure steps). Truncated runs (`horizon=`) are
coupled with full runs of the same rng state. Do not edit it; subclass or
copy into your own directory if you need more.

`research/efficiency/baseline.py` gives what the current framework spends
(10 seeds each, replicates used = "runs"):

| problem | variant | declaration | runs (mean) | cost/run |
|---|---|---|--:|--:|
| moons_mlp | healthy | bounds | 43.9 | 348 |
| moons_mlp | broken | bounds | 39.3 | 348 |
| moons_mlp | healthy | var=(2 sd)^2 | 4.1 | 348 |
| moons_mlp | broken | var=(2 sd)^2 | 19.4 | 348 |
| linreg_sgd | healthy | bounds | 141.8 | 800 |
| linreg_sgd | broken | bounds | 19.4 | 800 |
| linreg_sgd | healthy | var=(2 sd)^2 | 2.0 | 800 |
| linreg_sgd | broken | var=(2 sd)^2 | 5.2 | 800 |
| metropolis_mean | healthy | bounds | 78.8 | 8000 |
| metropolis_mean | broken | bounds | 175.1 | 8000 |
| metropolis_mean | healthy | var=(2 sd)^2 | 6.2 | 8000 |
| metropolis_mean | broken | var=(2 sd)^2 | 10.3 | 8000 |

Observed correlations (60 healthy runs) of checkpoint metrics with the final
metric: moons 0.05/0.19/0.37/0.54/0.82 at steps 10/20/40/75/150 of 300;
linreg ~0 at every checkpoint (it is at stationarity from step ~200, so the
final value is SGD iterate noise); MCMC ~0/0/0/0.35/0.61 at 250..4000 of
8000. Known-mean auxiliaries are weakly correlated with the final metric
(|r| <= 0.15 for moons; 0.45 for the MCMC proposal mean).

A known limit: with bounds alone, a pass needs at least
ln(1/miss_prob)/ln(x/m) full replicates when every replicate scores x and
the BAD boundary is m (footnote in ml-training.md; 38 for moons, where the
framework uses ~44). Any reduction in the number of *full* replicates below
such floors must come from extra information or extra assumptions -- say
which.

## Rules

- Work only in your own directory `research/efficiency/<thread>/`. Prototype
  code there; do not edit `src/`, `tests/`, `docs/`, or other threads' dirs.
  Do not commit or push.
- Run Python with `uv run python ...` from the repo root (add
  `research/efficiency` to `sys.path` to import `problems`).
- The machine has 4 CPUs shared by six concurrent investigations: keep each
  simulation to a few minutes and use at most 1 extra process.
- Write `research/efficiency/<thread>/NOTES.md`: each idea, its validity
  argument (per the three points above), measured gains on the shared
  problems (replicates, procedure steps, wall time; healthy and broken),
  error-rate checks, limitations, and an API sketch of how it would surface
  in `@stochastic_test` generically. Keep every number reproducible by a
  script in your directory, and note the command.
- Be candid about negative results; an idea that does not pay off, with
  the reason, is a useful finding.
