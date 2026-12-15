"""Which regime is each shared problem's decisive e-process in?

For the betting e-process that decides the test (pass: against the nearest
BAD region; fail: against OK), with gap g between the true mean and the
null, distance r from the null to the edge of the declared support behind
it, and run-to-run variance s^2, the optimal capped bet grows at about

    g / r                  if s^2 <= g r   (RANGE-limited: s^2 hardly matters)
    g^2 / (2 s^2)          if s^2 >= g r   (VARIANCE-limited)

so s^2 / (g r) says how much variance reduction can matter under bounds
alone: nothing until it exceeds ~1.

    uv run python research/efficiency/variance_reduction/regime_table.py
"""

from __future__ import annotations

from anytime import config_from_claim
from common import load_pool
from vr_problems import VR

from pytest_stochastic.sequential import bad_regions, ok_nulls


def main():
    print(
        f"{'problem':16} {'variant':8} {'decides':7} {'null':>7} {'g':>7} {'r':>6} {'s^2':>9}"
        f" {'s^2/(g r)':>9}"
    )
    for name, prob in VR.items():
        pool = load_pool(name)
        config = config_from_claim(prob.claim)
        a, b = prob.claim["bounds"]
        for variant in ("healthy", "broken"):
            x = pool[f"{variant}/final"]
            mu, s2 = x.mean(), x.var()
            if variant == "healthy":
                # the pass e-process against the nearest BAD region
                cands = [(abs(mu - m), m, sign) for m, sign in bad_regions(config)]
                label = "pass"
            else:
                cands = [
                    (abs(mu - m), m, sign) for m, sign in ok_nulls(config) if (mu - m) * sign > 0
                ]
                label = "fail"
            g, m, sign = min(cands)
            r = (m - a) if sign == 1 else (b - m)
            print(
                f"{name:16} {variant:8} {label:7} {m:7.3f} {g:7.4f} {r:6.3f} {s2:9.3g}"
                f" {s2 / (g * r):9.2g}"
            )


if __name__ == "__main__":
    main()
