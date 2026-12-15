"""Exact and consistency checks for the multilevel e-process (mf.py).

1. NullGrid reproduces OneSidedEProcess at every null (same log e-values).
2. Every component of every null used by a multilevel test has
   E[exp g(X)] <= 1 for discrete distributions with mean exactly the null,
   supported on the level's declared bounds (and, for Catoni components,
   with variance <= the declared one) -- exact sums, no simulation.
3. The split-infimum process is <= the product of the processes at the
   truth's cell (the domination step of the validity argument), checked on
   random sample paths.

    uv run python research/efficiency/multifidelity/check_factors.py
"""

import numpy as np
from mf import CombinedNull, Level, NullGrid

from pytest_stochastic.sequential import OneSidedEProcess

rng = np.random.default_rng(0)

# 1. consistency
props = {"bounds": (-0.3, 0.7), "variance": 0.01}
nulls = np.linspace(-0.25, 0.65, 23)
grid = NullGrid(nulls, 0.05, props)
ref = [OneSidedEProcess(v, 1, 0.05, props) for v in nulls]
x = rng.uniform(-0.3, 0.7, size=40)
for xi in x:
    grid.update(xi)
    for e in ref:
        e.update(np.array([xi]))
err = np.max(np.abs(grid.log_e() - np.array([e.log_value for e in ref])))
print(f"1. max |NullGrid - OneSidedEProcess| = {err:.2e}")
assert err < 1e-9

# 2. exact E[exp g] <= 1 at mean == null
worst = -np.inf
for lo, hi, var in [
    (-1, 1, None),
    (-0.1, 0.25, None),
    (0, 1, None),
    (-0.05, 0.05, 1e-3),
    (-1, 1, 4e-4),
]:
    props = {"bounds": (lo, hi)} | ({"variance": var} if var else {})
    for gap in (0.01, 0.06, 0.3):
        nulls = lo + (hi - lo) * np.linspace(0.01, 0.99, 25)
        g = NullGrid(nulls, gap, props)
        for _ in range(300):
            k = rng.integers(2, 5)
            for i, v in enumerate(nulls):
                pts = rng.uniform(lo, hi, size=k)
                pts[0] = lo if rng.random() < 0.5 else pts[0]
                # weights with mean exactly v: solve on two extreme points
                p = rng.dirichlet(np.ones(k))
                mean = p @ pts
                # mix with the point mass that restores the mean
                target = hi if mean < v else lo
                t = (v - mean) / (target - mean)
                pts = np.append(pts, target)
                p = np.append(p * (1 - t), t)
                if var is not None:
                    vv = p @ (pts - v) ** 2
                    if vv > var:  # shrink towards v to meet the variance declaration
                        s = np.sqrt(var / vv)
                        pts = v + s * (pts - v)
                one = NullGrid(np.array([v]), gap, props)
                vals = []
                for xp in pts:
                    ii, _ = one.increments(xp)
                    vals.append(ii[0])
                vals = np.array(vals)  # (npts, J)
                fin = np.isfinite(one.logw[0])
                m = (p[:, None] * np.exp(vals[:, fin])).sum(0)
                worst = max(worst, m.max())
print(f"2. max over components of E[exp g] at mean == null: {worst:.12f}")
assert worst <= 1 + 1e-12

# 3. domination on random paths
levels = [Level(bounds=(0.0, 1.0)), Level(bounds=(-0.2, 0.3))]
h = 0.01
cn = CombinedNull(0.8, 1, levels, gap=0.06, h=h)
for trial in range(50):
    cn.reset()
    mu0 = rng.uniform(0.2, 0.9)
    mu1 = 0.8 - mu0 - rng.uniform(0, 0.05)
    if not -0.2 <= mu1 <= 0.3:
        continue
    j0 = int(np.floor((mu0 - 0.0) / h))  # truth's cell
    v0, v1 = 0.0 + (j0 + 1) * h, 0.8 - (0.0 + j0 * h)
    ref0 = OneSidedEProcess(v0, 1, 0.06, {"bounds": (0.0, 1.0)})
    ref1 = OneSidedEProcess(v1, 1, 0.06, {"bounds": (-0.2, 0.3)})
    for t in range(30):
        k = rng.integers(2)
        xk = rng.uniform(0, 1) if k == 0 else rng.uniform(-0.2, 0.3)
        cn.update(k, xk)
        (ref0 if k == 0 else ref1).update(np.array([xk]))
        assert cn.log_e() <= ref0.log_value + ref1.log_value + 1e-9
print("3. split-infimum <= product at the truth's cell on all paths: ok")
