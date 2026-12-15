# Worked example: testing a linear regression estimator

pytest-stochastic asks you to say what you know about a test statistic and
promises to make the most of it. This example puts numbers on that promise for
a realistic task: **verifying that OLS recovers the true slope of a linear
model**. The same estimator is tested three times with progressively more
declared. A classical fixed-sample-size test needs 75,886 samples when all it
knows is the range and 113 when it knows the sub-Gaussian parameter, for the
same guarantee. With early stopping, even the weakest declaration turns out to
be cheap.

## Setup

Consider the fixed-design linear model

$$Y_i = 1 + 2\,X_i + \varepsilon_i, \qquad
\varepsilon_i \sim \text{TruncatedNormal}(0,\,\sigma^2,\,[-T,\,T]),$$

where $X_1, \dots, X_{100}$ are an equally-spaced grid on $[0, 1]$,
$\sigma = 0.5$, and $T = 3\sigma = 1.5$.  Each call to a test function draws
fresh noise, fits OLS, and returns the estimated slope $\hat\beta_1$.

Because the design is fixed, we can write the OLS slope in closed form:

$$\hat\beta_1 = \beta_1 + \frac{\sum (x_i - \bar{x})\,\varepsilon_i}{S_{XX}},
\qquad S_{XX} = \sum (x_i - \bar{x})^2 \approx 8.50.$$

Since the errors are bounded in $[-T, T]$, the estimator is **exactly** bounded:

$$\hat\beta_1 \in \Big[\beta_1 - \frac{T \sum |x_i - \bar{x}|}{S_{XX}},\;
\beta_1 + \frac{T \sum |x_i - \bar{x}|}{S_{XX}}\Big]
\approx [-2.46,\; 6.46].$$

No clipping is needed &mdash; the bounds hold exactly.  The variance of
$\hat\beta_1$ equals $\text{Var}(\varepsilon) / S_{XX}$, where
$\text{Var}(\varepsilon)$ is the exact variance of the truncated normal
(slightly less than $\sigma^2$).  And because a truncated Gaussian inherits
the sub-Gaussian property of its parent, the sub-Gaussian parameter is
$\sigma / \sqrt{S_{XX}}$.

```python title="examples/test_ols_slope.py"
import numpy as np
from scipy.stats import truncnorm

from pytest_stochastic import stochastic_test

TRUE_SLOPE = 2.0
SIGMA = 0.5  # noise scale parameter
TRUNC_MULT = 3  # truncate at +/- 3 sigma
TRUNC_HALF_WIDTH = TRUNC_MULT * SIGMA  # T = 1.5
N_OBS = 100  # observations per regression

# Fixed design matrix
X = np.linspace(0, 1, N_OBS)
X_CENTERED = X - X.mean()
S_XX = float(X_CENTERED @ X_CENTERED)  # about 8.50

# Exact bounds: T * sum(|x_i^c|) / S_XX
_MAX_DEVIATION = TRUNC_HALF_WIDTH * float(np.sum(np.abs(X_CENTERED))) / S_XX
LOWER = TRUE_SLOPE - _MAX_DEVIATION  # about -2.46
UPPER = TRUE_SLOPE + _MAX_DEVIATION  # about  6.46

# Exact variance: Var(eps_trunc) / S_XX
_EPS_DIST = truncnorm(-TRUNC_MULT, TRUNC_MULT, loc=0, scale=SIGMA)
VARIANCE = float(_EPS_DIST.var() / S_XX)  # about 0.029

# Sub-Gaussian parameter: sigma / sqrt(S_XX)
SUB_GAUSSIAN_PARAM = SIGMA / np.sqrt(S_XX)  # about 0.172


def _ols_slope(rng):
    """Draw fresh truncated-normal noise and return the OLS slope estimate."""
    eps = _EPS_DIST.rvs(size=N_OBS, random_state=rng)
    y = 1.0 + TRUE_SLOPE * X + eps
    return float(X_CENTERED @ y / S_XX)
```

The module-level constants (`VARIANCE`, `SUB_GAUSSIAN_PARAM`, `LOWER`, `UPPER`)
are derived once from the model and reused by the tests below.  Every declared
property is exact &mdash; no approximations or negligibility arguments needed.

## Step 1 &mdash; Bounds only

The most basic declaration: we assert that every return value lies in
$[\approx\!-2.46,\;\approx\!6.46]$ (which holds exactly by construction).

```python
@stochastic_test(
    expected=TRUE_SLOPE,
    atol=0.1,
    bounds=(LOWER, UPPER),
    failure_prob=1e-8,
)
def test_slope_bounds_only(rng):
    return _ols_slope(rng)
```

A fixed-sample-size test has to size itself from the range $b - a \approx 8.91$
alone. Hoeffding's inequality gives

$$n_{\text{Hoeffding}} = \left\lceil \frac{(b - a)^2 \ln(2/\delta)}{2\,\varepsilon^2} \right\rceil = 75{,}886,$$

because it must budget for the worst variance a variable with this range can
have, $(b-a)^2/4 \approx 19.8$ &mdash; nearly 700 times the true variance of our
estimator. The framework's worst case is in the same league ($n_{\max} =
73{,}076$, from the Bentkus bound).

But the test does not run to the worst case. Its evidence process for bounded
data grows at a rate set by the variance the samples *actually* have, so it
discovers on its own that the slope estimates are tightly clustered, and stops:

```{ .text .no-copy }
examples/test_ols_slope.py::test_slope_bounds_only PASSED
    [sequential, n=172/73076, observed=1.99633]
```

About 180 samples instead of 75,886 &mdash; a **400&times; reduction** with no
additional knowledge declared.

## Step 2 &mdash; Bounds + variance

Adding the variance $\text{Var}(\hat\beta_1) \approx 0.029$ tells the framework
up front what Step 1 had to learn from the data:

```python
@stochastic_test(
    expected=TRUE_SLOPE,
    atol=0.1,
    bounds=(LOWER, UPPER),
    variance=VARIANCE,
    failure_prob=1e-8,
)
def test_slope_bounds_and_variance(rng):
    return _ols_slope(rng)
```

The worst case collapses from 73,076 to 153 samples. Several bounds can use a
variance; the framework evaluates all of them and takes the cheapest:

| Fixed-$n$ bound | Samples |
|---|--:|
| Median-of-means | 1,836 |
| Bernstein | 1,245 |
| Catoni | 148 |

Bernstein pays a range-dependent term $2(b-a)\ln(2/\delta)/(3\varepsilon)$ that
dominates here because the range is so wide; Catoni's M-estimator depends on
the variance alone. With early stopping the typical run is shorter still:

```{ .text .no-copy }
examples/test_ols_slope.py::test_slope_bounds_and_variance PASSED
    [sequential, n=20/153, observed=1.99198]
```

## Step 3 &mdash; Sub-Gaussian parameter

Because a truncated Gaussian inherits the sub-Gaussian property of its parent,
the OLS slope is sub-Gaussian with parameter $\sigma / \sqrt{S_{XX}}$.  This is
the tightest characterization of the tail behavior and avoids the looseness of
the bounded-range assumption entirely:

```python
@stochastic_test(
    expected=TRUE_SLOPE,
    atol=0.1,
    sub_gaussian_param=SUB_GAUSSIAN_PARAM,
    failure_prob=1e-8,
)
def test_slope_sub_gaussian(rng):
    return _ols_slope(rng)
```

$$n_{\text{Sub-Gaussian}} = \left\lceil \frac{2\sigma_{\text{sg}}^2 \ln(2/\delta)}{\varepsilon^2} \right\rceil = 113$$

```{ .text .no-copy }
examples/test_ols_slope.py::test_slope_sub_gaussian PASSED
    [sequential, n=14/117, observed=1.99432]
```

## Summary

```bash
pytest examples/test_ols_slope.py -v
```

| Declared properties | Fixed $n$, classical | Worst case $n_{\max}$ | Typical samples used |
|---|--:|--:|--:|
| `bounds` | 75,886 (Hoeffding) | 73,076 | ~180 |
| `bounds` + `variance` | 1,245 (Bernstein) | 153 | ~23 |
| `sub_gaussian_param` | 113 (sub-Gaussian) | 117 | ~16 |

All three tests verify the same property &mdash; that $\hat\beta_1$ concentrates
around $2.0$ &mdash; with the same flakiness budget ($\delta = 10^{-8}$, i.e.
less than one false failure in 100 million runs) and a false-pass probability of
at most $10^{-3}$ for a slope that is off by $0.2$.

Two lessons:

- **Early stopping does most of the work.** Even with nothing but bounds
  declared, the test stops within a few hundred samples, because the evidence
  adapts to the data.
- **Declarations tighten the worst case**, which matters when a test might land
  in the indifference zone, and they speed up the typical case further when the
  declared property is much stronger than what bounds imply.

The sample counts of the last column vary a little from run to run, since
stopping depends on the data; the worst case never changes. To see how the
counts respond to `miss_prob` and the tolerance, read
[Early stopping](sequential.md).
