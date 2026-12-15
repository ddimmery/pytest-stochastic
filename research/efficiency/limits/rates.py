"""Per-sample evidence (nats) on point-mass data y = d > 0, variance var = 1.

* floor:   ln(1 + d^2)            (Cantelli; no valid factor can beat it)
* cantelli: ln((d + u)^2 / (1 + u^2)) with u = 1/d_design (the design gap
            d_design = d/2, as when the healthy value sits 2x further from the
            BAD boundary than the design gap)
* catoni*: max over lam of phi(lam d) - lam^2/2 (best Catoni bet, no grid
            or weight losses), phi(u) = log(1 + u + u^2/2)
* fw catoni: the framework's 5-bet Catoni mixture, its own weights, for
            design gap d/2, as the average log-growth over 3 samples

    uv run python research/efficiency/limits/rates.py
"""

import math

import numpy as np
from scipy.optimize import minimize_scalar

from pytest_stochastic.sequential import OneSidedEProcess


def catoni_best(d):
    f = lambda lam: -(math.log1p(lam * d + (lam * d) ** 2 / 2) - lam**2 / 2)  # noqa: E731
    return -minimize_scalar(f, bounds=(0, 50), method="bounded").fun


print(f"{'d/sigma':>7} {'floor':>7} {'cantelli':>8} {'catoni*':>8} {'fw catoni':>9}")
for d in (0.5, 1, 2, 3, 3.4, 5, 10, 30):
    u = 1 / (d / 2)
    cant = math.log((d + u) ** 2 / (1 + u * u))
    fw = OneSidedEProcess(0.0, 1, d / 2, {"variance": 1.0}).update(np.full(3, d))[-1] / 3
    print(f"{d:7.1f} {math.log1p(d * d):7.2f} {cant:8.2f} {catoni_best(d):8.2f} {fw:9.2f}")

# Sanity check of the moment-constrained KL_inf (convex dual, lib.py) against
# the closed-form point-mass value -ln p* (Cantelli / bounds).
from lib import kl_inf_variance, p_star  # noqa: E402

print("\nKL_inf on point masses vs -ln p*:")
for d, var, a in (
    (0.1, 0.001, -0.84),
    (0.107, 0.001, -0.84),
    (0.3, 0.016, -4.2),
    (0.5, 1.0, -0.2),
):
    k = kl_inf_variance(np.array([d]), var, (a, 10.0))
    p = p_star(d, 0.0, 1, {"bounds": (a, 10.0), "variance": var})
    print(f"  d={d} var={var} a={a}: KL_inf={k:.9f}  -ln p*={-math.log(p):.9f}")
