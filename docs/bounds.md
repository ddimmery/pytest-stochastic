# Concentration Bounds Reference

Every stochastic test has a worst-case sample size $n_{\max}$: the number of samples at which the fixed-sample-size rule "pass iff the estimate is within $\varepsilon$ of `expected`" is guaranteed to honour both error budgets. pytest-stochastic computes it from the tightest applicable concentration inequality in the registry described here.

With [early stopping](guide/sequential.md) (the default) most tests finish long before $n_{\max}$; the bound then acts as the cap and decides the tests that reach it. With `sequential=False` the test always draws exactly this many samples.

## What a Bound Has to Deliver

The fixed-$n$ rule must control two kinds of event (see [the guarantees](guide/sequential.md#the-two-hypotheses)):

- a **false failure**: the claim holds, yet the estimate lands $\varepsilon$ or more away on a failing side. A two-sided test has two such tails, a one-sided test one;
- a **false pass**: the mean is off by $2\varepsilon$ or more, yet the estimate lands within $\varepsilon$ of `expected` &mdash; again a deviation of at least $\varepsilon$ from the true mean, in one direction.

So every event is "the estimator misses the true mean by $\varepsilon$ in one direction", and a bound is sound once each such tail has probability at most the **per-tail budget**

$$\tau = \min\!\Big(\frac{\delta}{k},\; \beta\Big), \qquad L = \ln\frac{1}{\tau},$$

where $\delta$ is the false-failure budget, $\beta$ the false-pass budget and $k = 2$ for two-sided tests, $k = 1$ for one-sided ones. With `sequential=False`, $\delta$ = `failure_prob` and $\beta$ = `miss_prob`: for a two-sided test at the default budgets this is the familiar $L = \ln(2/\texttt{failure\_prob})$. With early stopping the fixed-$n$ stage receives half of each budget (the sequential stage takes the rest), i.e. $L = \ln(4/\texttt{failure\_prob})$, which raises $n_{\max}$ by a few percent.

## Bound Selection

For a given test, the framework:

1. Filters bounds whose required properties are among the declared properties
2. Filters bounds that support the requested test side
3. Evaluates each remaining bound's sample size formula
4. Selects the bound requiring the fewest samples

## Available Bounds

### Hoeffding

**Required properties:** `bounds`
**Sides:** two-sided, greater, less
**Estimator:** sample mean

$$n = \left\lceil \frac{(b-a)^2 L}{2\varepsilon^2} \right\rceil$$

The standard bound for bounded random variables $X_i \in [a, b]$. It uses nothing but the range, so it budgets for the largest variance the range allows, $(b-a)^2/4$.

### Chernoff-KL

**Required properties:** `bounds`
**Sides:** two-sided, greater, less
**Estimator:** sample mean

Hoeffding's inequality in its tight relative-entropy form (Hoeffding 1963, Theorem 1). For samples rescaled to $[0, 1]$ with mean $p$, and $t = \varepsilon/(b-a)$,

$$P(\bar{X} \ge p + t) \le \exp\!\big(-n\,\mathrm{KL}(p + t \,\Vert\, p)\big), \qquad \mathrm{KL}(q \Vert p) = q\ln\frac{q}{p} + (1-q)\ln\frac{1-q}{1-p},$$

so each tail event needs $n \ge L / \mathrm{KL}(p + t \Vert p)$, evaluated at the mean that event has: `expected` for false failures, `expected` $\pm\, 2\varepsilon$ for false passes. The largest requirement is used.

Since $\mathrm{KL}(p+t \Vert p) \ge 2t^2$ this never needs more samples than Hoeffding, and it needs far fewer when the mean is near an end of the range, where a bounded variable cannot have much variance: an accuracy near 1, an error rate near 0.

### Bentkus

**Required properties:** `bounds`
**Sides:** two-sided, greater, less
**Estimator:** sample mean

Bentkus (2004) compares the sum of bounded variables with a binomial directly: for samples in $[0, 1]$ with mean $p$,

$$P(\bar{X} \geq p + t) \leq \frac{e^2}{2} \cdot P\big(\text{Bin}(n, p) \geq \lfloor n (p + t) \rfloor\big).$$

The required $n$ is found by numerically inverting this inequality for every tail event (at the mean each event has, as for Chernoff-KL) and is re-verified at the returned $n$. The floor keeps the evaluation on the conservative side of the theorem's log-concave interpolation. Being a comparison with the exact binomial tail rather than its exponential bound, it typically needs about 5% fewer samples than Chernoff-KL at small error budgets, and is the bound usually selected when only `bounds` are declared. (When the tolerance is so small relative to the range that $n$ would exceed about $10^9$, the binomial tail can no longer be evaluated and the Chernoff-KL sample size is used.)

### Symmetric ("anderson")

**Required properties:** `bounds`, `symmetric`
**Sides:** two-sided only
**Estimator:** sample mean

$$w(\mu) = \min(b - \mu,\; \mu - a), \qquad n = \left\lceil \frac{2\,w^2 L}{\varepsilon^2} \right\rceil$$

A distribution symmetric about its mean $\mu$ with support in $[a, b]$ actually has $\text{ess sup}|X - \mu| \leq w(\mu)$: any mass at $\mu + d$ with $d > w(\mu)$ would require matching mass outside $[a, b]$. Hoeffding therefore applies with the reduced range $2w(\mu) \leq b - a$.

$w$ in the formula is the largest of $w(\mu)$ over the means the rule has to cope with: `expected` itself and the false-pass boundaries `expected` $\pm\, 2\varepsilon$ (where they fall inside the bounds). An improvement over Hoeffding whenever `expected` is off-center in $[a, b]$, and identical when centered. Requires $a <$ `expected` $< b$.

### Bernstein

**Required properties:** `bounds`, `variance`
**Sides:** two-sided, greater, less
**Estimator:** sample mean

$$n = \left\lceil \frac{2\sigma^2 L}{\varepsilon^2} + \frac{2(b-a) L}{3\varepsilon} \right\rceil$$

Exploits both the range and a declared variance. Its second term grows with the range, so for a variable with a wide range and a small variance Catoni (below) is usually tighter.

### Bernstein (Tuned)

**Required properties:** `bounds`, `variance_tuned`
**Sides:** two-sided, greater, less
**Estimator:** sample mean

Same formula as Bernstein, but uses the machine-discovered variance from `--stochastic-tune` instead of a user-declared variance. The tuned variance is a distribution-free upper confidence bound (Maurer-Pontil), so the resulting guarantee is $\text{failure\_prob} + \text{confidence}$ (the UCB's own failure budget, $10^{-8}$ by default). See [Tune Mode](guide/tune-mode.md).

### Sub-Gaussian

**Required properties:** `sub_gaussian_param`
**Sides:** two-sided, greater, less
**Estimator:** sample mean

$$n = \left\lceil \frac{2\sigma^2 L}{\varepsilon^2} \right\rceil$$

For distributions satisfying the sub-Gaussian tail condition with parameter $\sigma$. Many common distributions are sub-Gaussian: bounded distributions (with $\sigma = (b-a)/2$), Gaussian ($\sigma$ equals the standard deviation), and any distribution with a suitably bounded MGF.

### Catoni

**Required properties:** any of `variance`, `variance_tuned`, `moment_bound`
**Sides:** two-sided, greater, less
**Estimator:** Catoni M-estimator (finite variance) / median-of-means (infinite variance)

The bound for heavy tails: it needs only a moment bound, no range and no tail condition.

With a variance bound $\sigma^2$ &mdash; declared directly, tuned, or implied by `moment_bound=(p, M)` with $p \ge 2$ through $\sigma^2 \le M^{2/p}$ (Lyapunov) &mdash; Catoni's M-estimator (Catoni 2012) with influence function $\psi(x) = \text{sign}(x) \cdot \ln(1 + |x| + x^2/2)$ requires

$$n = \left\lceil 2 L \left(\frac{\sigma^2}{\varepsilon^2} + 1\right) \right\rceil,$$

a sub-Gaussian rate up to the "+1", without any sub-Gaussian assumption. It always requires fewer samples than median-of-means.

For `moment_bound=(p, M)` with $1 < p < 2$ (possibly infinite variance), the estimator is median-of-means with blocks sized via the von Bahr&ndash;Esseen inequality:

$$B = \left\lceil \left(\frac{8M}{\varepsilon^p}\right)^{1/(p-1)} \right\rceil, \quad k_b = \lceil 8 L \rceil, \quad n = k_b \cdot B$$

### Median-of-Means

**Required properties:** `variance`
**Sides:** two-sided, greater, less
**Estimator:** median-of-means

$$k_b = \lceil 8 L \rceil, \quad n = k_b \cdot \left\lceil \frac{4\sigma^2}{\varepsilon^2} \right\rceil$$

Splits the samples into $k_b$ blocks, computes each block's mean, and takes the median. The block size $\lceil 4\sigma^2/\varepsilon^2 \rceil$ makes each block's failure probability at most $1/4$ by Chebyshev; the median then fails only if at least half the blocks fail, which by Hoeffding happens with probability at most $e^{-k_b/8} \leq \tau$. Kept in the registry as a simple reference construction; Catoni's bound needs roughly 16 times fewer samples under the same assumption and is selected instead.

## Comparison

Fixed sample sizes (`sequential=False`) for a two-sided test with $\varepsilon = 0.05$ and `failure_prob` $= 10^{-8}$ on a $[0, 1]$-bounded distribution with variance $1/12$:

| Bound | Declared properties | $n$ |
|-------|-------------------|--:|
| Median-of-Means | `variance` | 20,502 |
| Hoeffding | `bounds` | 3,823 |
| Sub-Gaussian ($\sigma = 0.5 = (b-a)/2$) | `sub_gaussian_param` | 3,823 |
| Chernoff-KL, `expected=0.5` | `bounds` | 3,817 |
| Bentkus, `expected=0.5` | `bounds` | 3,581 |
| Symmetric, `expected=0.3` | `bounds` + `symmetric` | 2,447 |
| Chernoff-KL, `expected=0.9` | `bounds` | 2,282 |
| Bentkus, `expected=0.9` | `bounds` | 2,169 |
| Bernstein | `bounds` + `variance` | 1,530 |
| Catoni | `variance` | 1,313 |
| Sub-Gaussian ($\sigma = \sqrt{1/12}$) | `sub_gaussian_param` | 1,275 |

The effect of where the mean sits in the range, for the bounds that use it (same $\varepsilon$ and budgets, bounds $[0, 1]$):

| `expected` | Hoeffding | Chernoff-KL | Bentkus |
|--:|--:|--:|--:|
| 0.5 | 3,823 | 3,817 | 3,581 |
| 0.7 | 3,823 | 3,612 | 3,401 |
| 0.9 | 3,823 | 2,282 | 2,169 |
| 0.95 | 3,823 | 1,755 | 1,683 |
| 0.99 | 3,823 | 1,274 | 1,214 |

The ordering depends on the specific parameters, which is why the framework evaluates every applicable bound rather than following a fixed preference. (A bounded distribution is always sub-Gaussian with $\sigma = (b-a)/2$, which exactly recovers Hoeffding; the sub-Gaussian bound only helps when you can certify a smaller $\sigma$.)

These are worst cases. The same test with early stopping typically uses a small fraction of them &mdash; see [Early Stopping](guide/sequential.md#what-determines-the-sample-count).

## References

- W. Hoeffding (1963). Probability inequalities for sums of bounded random variables. *J. Amer. Statist. Assoc.* 58(301).
- V. Bentkus (2004). On Hoeffding's inequalities. *Ann. Probab.* 32(2).
- O. Catoni (2012). Challenging the empirical mean and empirical variance: a deviation study. *Ann. Inst. H. Poincaré Probab. Statist.* 48(4).
- B. von Bahr, C.-G. Esseen (1965). Inequalities for the $r$th absolute moment of a sum of random variables, $1 \le r \le 2$. *Ann. Math. Statist.* 36(1).
- A. Maurer, M. Pontil (2009). Empirical Bernstein bounds and sample variance penalization. *COLT*.
