# Early stopping

A fixed-sample-size test must budget for the worst case: it draws the full $n$ demanded by its concentration inequality even when the first few dozen samples already settle the question. pytest-stochastic instead accumulates evidence sample by sample and stops the moment a verdict is certified. This page explains what is guaranteed, what determines the number of samples, and why stopping early does not compromise the guarantees.

## The two hypotheses

A test with expected value $\mu_0$ and tolerance $\text{tol}$ distinguishes two situations:

| `side` | OK &mdash; the test should pass | BAD &mdash; the test should fail |
|---|---|---|
| `"two-sided"` | $\mu = \mu_0$ | $\lvert\mu - \mu_0\rvert \ge 2\,\text{tol}$ |
| `"greater"` | $\mu \ge \mu_0$ | $\mu \le \mu_0 - 2\,\text{tol}$ |
| `"less"` | $\mu \le \mu_0$ | $\mu \ge \mu_0 + 2\,\text{tol}$ |

and makes one promise about each, valid whenever the declared distributional properties hold:

$$P(\text{test fails} \mid \text{OK}) \le \texttt{failure\_prob}, \qquad P(\text{test passes} \mid \text{BAD}) \le \texttt{miss\_prob}.$$

Between OK and BAD lies an *indifference zone* in which either verdict is acceptable. There the test behaves like the plain rule "pass iff the estimate is within $\text{tol}$ of $\mu_0$": a mean well inside the tolerance passes, a mean well outside it fails, and a mean near the threshold $\mu_0 \pm \text{tol}$ may go either way.

These are the same two guarantees a fixed-sample-size test provides once its estimator is $\text{tol}$-accurate. Early stopping keeps them and reaches the verdict sooner.

### At the edge of the range

With declared `bounds`, a hypothesis that touches the edge of the range is refuted by a single sample. "The error rate is 0" (`expected=0, bounds=(0, 1)`) is false the moment one error is observed; "the mean is at least 1" is false the moment one sample falls short of 1. Both inferences are exact, yet neither says whether the mean is within the tolerance &mdash; and a test that stopped on them would be deciding the indifference zone on a coincidence (an early error among the first few dozen samples puts the running mean above a 1% tolerance, whatever the true rate).

The hypotheses actually tested are therefore kept clear of the edge. A boundary is never closer to the edge of the range behind it than to the decision threshold $\mu_0 \pm \text{tol}$ in front of it:

- a **pass** rules out every mean beyond $\min\big(\mu_0 + 2\,\text{tol},\ \tfrac{1}{2}(\mu_0 + \text{tol} + b)\big)$, and the mirror image below;
- a **fail** towards larger values rules out every mean up to $\max\big(\mu_0,\ \tfrac{1}{2}(a + \mu_0 + \text{tol})\big)$, and the mirror image for smaller values.

Both adjustments enlarge the hypothesis that has to be refuted before the test may stop, so the two promises above continue to hold as stated. In practice: a test of "error rate 0, within 1%" passes an error rate of 0.2% as reliably as the fixed-sample-size rule would, and stops with a failure only on evidence that the rate exceeds 0.5%. The adjustment applies only when `expected` lies within `tol` of a bound (for failing) or within `3 tol` of one (for passing); everywhere else the hypotheses are exactly those of the table.

## What determines the sample count

The test stops with a **pass** once it has ruled out BAD, and with a **fail** once it has ruled out OK. Three things set the pace.

**`miss_prob` governs passing tests.** A pass requires evidence of strength $\ln(1/\texttt{miss\_prob})$ against BAD. For the quick-start test (`expected=0.5, atol=0.05, bounds=(0, 1)`, uniform samples):

| | Samples used (typical) |
|---|--:|
| Fixed sample size, Hoeffding | 3,823 |
| `sequential=False` (best fixed-$n$ bound) | 3,581 |
| `miss_prob=1e-8` | ~430 |
| `miss_prob=1e-3` (default) | ~190 |
| `miss_prob=0.05` | ~100 |

**`failure_prob` governs failing tests &mdash; and is otherwise free.** A fail requires evidence of strength $\ln(1/\texttt{failure\_prob})$ against OK. A test that passes never needs that evidence: with `failure_prob` anywhere from $10^{-4}$ to $10^{-10}$ the test above uses the same ~190 samples. Keeping `failure_prob` tiny therefore costs a healthy test suite nothing, and makes the rare failure trustworthy.

**The data govern everything else.** Evidence accumulates fast when samples vary little or when the true mean is far from the hypothesis being ruled out, and slowly otherwise:

| Scenario (bounds only, default budgets) | Fixed $n$ (Hoeffding) | Typical samples |
|---|--:|--:|
| Uniform(0, 1), `expected=0.5, atol=0.05` | 3,823 | ~190 |
| Bernoulli(0.5), same test (largest possible variance) | 3,823 | ~560 |
| Mean 0.5, standard deviation 0.02, same test | 3,823 | ~35 |
| OLS slope of the [worked example](example.md), range 8.9, s.d. 0.17 | 75,886 | ~180 |
| Accuracy 0.96 against `expected=0.9, atol=0.03, side="greater"` | 10,234 | ~125 |

The script [`benchmarks/sample_counts.py`](https://github.com/ddimmery/pytest-stochastic/blob/main/benchmarks/sample_counts.py) reproduces this comparison for a dozen scenarios, at the default `miss_prob` and with both error rates held at $10^{-8}$ (where the reduction ranges from about 3&times; to over 100&times;).

A mean in the indifference zone, close to $\mu_0 \pm \text{tol}$, is the one case where evidence never accumulates either way; such a test runs to the worst case $n_{\max}$ and is decided there. That is the correct behaviour &mdash; the question is genuinely hard &mdash; and a reminder to choose a tolerance with some room around the values you expect.

!!! tip "Tuning an expensive test"

    When each sample is costly, in order of effect:

    1. Raise `miss_prob` (say to 0.01 or 0.05). The sample count of a passing test is roughly proportional to $\ln(1/\texttt{miss\_prob})$.
    2. Widen the tolerance to the largest deviation you can accept missing. Evidence grows with the distance between the truth and the BAD boundary $\mu_0 \pm 2\,\text{tol}$.
    3. Declare what you know: tight `bounds`, and a `variance` or `sub_gaussian_param` if you can justify one.
    4. Leave `failure_prob` alone.

## The worst case

Every test has a cap $n_{\max}$, computed from the tightest applicable [concentration bound](../bounds.md). If the evidence is still inconclusive after $n_{\max}$ samples, the classical fixed-sample-size rule decides. The verbose report shows both numbers (`n=157/3702`).

Sharing the error budgets between the two stages costs a little: $n_{\max}$ is typically 3&ndash;5% above the sample size of the same test with `sequential=False`.

## Disabling early stopping

```python
@stochastic_test(expected=0.5, atol=0.05, bounds=(0, 1), sequential=False)
```

The test then draws exactly the fixed sample size on every run and applies the tolerance rule. Both guarantees still hold. This is the right choice when the sample count itself must be reproducible, e.g. for benchmarking.

## Why stopping early is valid

Checking a classical test after every sample and stopping at the first "significant" result is not valid: given enough looks, a true hypothesis is eventually rejected. Doing this by hand &mdash; rerunning a flaky test until it passes is the everyday version &mdash; inflates error rates many times over.

The evidence here is of a different kind, built for continuous monitoring. For each hypothesis $H$ the framework maintains a **test supermartingale**: a non-negative process $E_1, E_2, \dots$ computed from the samples, starting at $E_0 = 1$, whose expectation never increases while $H$ is true. It can be read as the wealth of a gambler betting against $H$ at odds that are fair, or worse, when $H$ holds. **Ville's inequality** bounds the probability that such a process *ever* becomes large:

$$P\big(\exists\, n : E_n \ge 1/\alpha\big) \le \alpha \quad \text{under } H.$$

The bound holds simultaneously for all $n$, so the test may look after every sample and stop whenever it likes. The stopping rule is:

- **Fail** once the process against OK has reached $1/\texttt{failure\_prob}$[^split] and the running mean currently fails the tolerance rule.
- **Pass** once the process against each BAD region has reached $1/\texttt{miss\_prob}$ and the running mean currently satisfies the tolerance rule.

Requiring agreement with the tolerance rule can only make the two error events rarer; it is what makes the verdict in the indifference zone the sensible one.

[^split]: More precisely, each error budget is split by a union bound between the sequential stage and the fixed-sample-size decision at $n_{\max}$: half of `failure_prob` to each, and nearly all of `miss_prob` to the sequential stage.

### The evidence processes

Each process is a fixed mixture $\sum_j w_j \prod_{i \le n} \exp g_j(X_i)$ over a small grid of bet sizes $\lambda_j$, with a factor chosen per declared property so that $\mathbb{E}[\exp g_j(X)] \le 1$ under the hypothesis $\mathbb{E}[X] \le m$ (the mirror image handles $\mathbb{E}[X] \ge m$):

| Declared property | Per-sample factor $\exp g(x)$, with $y = x - m$ | Valid because |
|---|---|---|
| `bounds=(a, b)` | $1 + \lambda y$, $\;0 < \lambda \le 1/(m - a)$ | linear in $y$ and non-negative on $[a, b]$ |
| `sub_gaussian_param` | $\exp(\lambda y - \lambda^2\sigma^2/2)$ | the sub-Gaussian moment-generating-function bound |
| `variance` | $\exp(\phi_2(\lambda y) - \lambda^2\sigma^2/2)$ | Catoni's inequality $e^{\phi_2(u)} \le 1 + u + u^2/2$ |
| `moment_bound=(p, M)`, $p < 2$ | $\exp(\phi_p(\lambda y) - \lambda^p M/p)$ | $e^{\phi_p(u)} \le 1 + u + \lvert u\rvert^p/p$ |

where $\phi_p(u) = \operatorname{sign}(u)\,\ln(1 + |u| + |u|^p/p)$. When several properties are declared their processes are averaged, so the test benefits from whichever is most informative for the data at hand.

The process for `bounds` is the *betting* (capital) process of Waudby-Smith and Ramdas. It deserves a remark: its growth depends on the variance the data actually have, not on the worst variance the bounds allow, so a bounded statistic with small spread stops early without any variance declaration.

The mixture weights and bet sizes are fixed before any data are seen and affect only efficiency, never validity. Validity of every factor is verified in the test suite by exact computation over discrete distributions, and the end-to-end error rates by simulation.

### Reproducibility

The stopping rule is evaluated at every sample, in the order the samples were drawn. For a given `seed` the verdict, the number of samples and the reported mean are therefore identical from run to run, bit for bit &mdash; independent of how many samples happened to be drawn between two looks at the evidence, which varies with the speed of the machine.

### References

- J. Ville (1939). *Étude critique de la notion de collectif.*
- H. Robbins (1970). Statistical methods related to the law of the iterated logarithm. *Ann. Math. Statist.* 41(5).
- O. Catoni (2012). Challenging the empirical mean and empirical variance: a deviation study. *Ann. Inst. H. Poincaré Probab. Statist.* 48(4).
- S. R. Howard, A. Ramdas, J. McAuliffe, J. Sekhon (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Ann. Statist.* 49(2).
- I. Waudby-Smith, A. Ramdas (2024). Estimating means of bounded random variables by betting. *J. R. Stat. Soc. B* 86(1).
- H. Wang, A. Ramdas (2023). Catoni-style confidence sequences for heavy-tailed mean estimation. *Stoch. Process. Appl.* 163.
