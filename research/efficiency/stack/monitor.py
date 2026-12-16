"""Monitoring mode: accumulate evidence across commits instead of certifying each.

Today every CI run certifies its commit from scratch, and the pass certificate
is what costs ~ln(1/miss_prob)/r runs. Detecting a bug is cheaper. In
monitoring mode each commit contributes k runs to an e-detector that watches
the whole history for evidence against OK.

Validity. Under OK every run's conditional mean is on the OK side of the
claim. The commits' distributions may differ from one another (benign changes
move the mean around freely). For every start index j and bet lam, the
product w_lam * prod_{i=j..t} (1 + lam y_i) is then a non-negative
supermartingale started at w_lam. Ville and a union bound over j and lam give

    P(false alarm within N runs) <= N * alpha.

The detector is CUSUM-style, with the max over starts kept per bet; the
alarm is the max over bets. It needs bounds only and works for any function.

    uv run python research/efficiency/stack/monitor.py   # ~1 min
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "limits"))
sys.path.insert(0, str(HERE.parent))

from lib import load_pools  # noqa: E402
from problems import PROBLEMS  # noqa: E402


def detectors(claim):
    """(m, sign) pairs for the OK half-hypotheses; sign=-1 tests mean >= m."""
    e = claim["expected"]
    out = []
    if claim["side"] in ("greater", "two-sided"):
        out.append((e, -1))
    if claim["side"] in ("less", "two-sided"):
        out.append((e, 1))
    return out


class Detector:
    def __init__(self, claim, alpha):
        a, b = claim["bounds"]
        tol = claim["atol"]
        self.parts = []
        dets = detectors(claim)
        log_thr = math.log(len(dets) / alpha)
        for m, sign in dets:
            y_min = (a - m) if sign == 1 else (m - b)
            cap = 1.0 / -y_min
            gap = 2 * tol
            lam_lo = gap / ((b - a) ** 2 / 4 + gap**2)
            j = min(12, max(2, 1 + math.ceil(math.log2(cap / lam_lo))))
            lam = np.geomspace(lam_lo, cap, j)
            w = np.full(j, 0.5 / (j - 1))
            w[-1] = 0.5
            self.parts.append([m, sign, lam, np.log(w), np.full(j, -np.inf)])
        self.log_thr = log_thr

    def update(self, x):
        """Feed runs one at a time; return index of the alarming run or None."""
        for i, xi in enumerate(x):
            for part in self.parts:
                m, sign, lam, logw, logc = part
                y = sign * (xi - m)
                with np.errstate(divide="ignore"):
                    f = np.log(np.maximum(1 + lam * y, 0.0))
                logc[:] = np.maximum(logc, 0.0) + f  # CUSUM: restart when below 1
                if np.max(logc + logw) >= self.log_thr:
                    return i
        return None


def history(draw_ok, draw_bad, k, n_ok, n_bad_max, alpha, rng):
    """Commits 1..n_ok healthy, then broken. Returns (false_alarm_commit, delay)."""
    det = Detector(CLAIM, alpha)
    for c in range(n_ok):
        if det.update(draw_ok(rng, k)) is not None:
            return c, None
    for c in range(n_bad_max):
        if det.update(draw_bad(rng, k)) is not None:
            return None, c + 1
    return None, math.inf


CLAIM: dict = {}


def main():
    global CLAIM
    pools = load_pools()
    rng = np.random.default_rng(5)
    print("Detection: 50 healthy commits, then the broken variant; alpha = 1e-8 per run")
    print("(over 1e5 runs of project history a false alarm has probability <= 1e-3).")
    print(
        f"{'problem':16} {'k runs/commit':>13} {'vs certifying':>13} "
        f"{'delay (commits) median / 90%':>30} {'false alarms':>12}"
    )
    base = {"moons_mlp": 44.0, "linreg_sgd": 141.9, "metropolis_mean": 78.8}
    for name, prob in PROBLEMS.items():
        CLAIM = prob.claim
        h, b = pools[f"{name}/healthy"], pools[f"{name}/broken"]
        # benign drift: each healthy commit shifts its outcomes towards the
        # claim's threshold by a random amount (still OK), clipped to bounds
        lo, hi = prob.claim["bounds"]

        def ok(r, n, pool=h, c=prob.claim):
            shift = r.uniform(0, 0.5) * c["atol"] * (1 if c["side"] == "less" else -1)
            if c["side"] == "two-sided":
                shift = r.uniform(-0.5, 0.5) * c["atol"]
            return np.clip(r.choice(pool, size=n) + shift, lo, hi)

        for k in (1, 2, 4):
            delays, fa = [], 0
            for _ in range(200):
                f, d = history(ok, lambda r, n, p=b: r.choice(p, size=n), k, 50, 2000, 1e-8, rng)
                fa += f is not None
                if d is not None:
                    delays.append(d)
            d = np.array(delays)
            print(
                f"{name:16} {k:13d} {base[name] / k:12.0f}x "
                f"{np.median(d):>20.0f} / {np.quantile(d, 0.9):<8.0f} {fa:>9}/200"
            )

    # Validity at a measurable level: long healthy histories, alpha = 1e-3,
    # outcomes placed exactly on the OK boundary (the worst case).
    print("\nFalse alarms at alpha = 1e-3 with every commit exactly on the OK boundary,")
    print("200 commits x 1 run (bound: P <= N alpha = 0.2):")
    for name, prob in PROBLEMS.items():
        CLAIM = prob.claim
        a, b = prob.claim["bounds"]
        e = prob.claim["expected"]
        # two-point law with mean exactly e: mass at a and b, the hardest for betting
        p_b = (e - a) / (b - a)
        draw = lambda r, n, a=a, b=b, p=p_b: np.where(r.uniform(size=n) < p, b, a)  # noqa: E731
        alarms = sum(history(draw, draw, 1, 200, 0, 1e-3, rng)[0] is not None for _ in range(2000))
        print(f"  {name:16} {alarms / 2000:.4f}")


if __name__ == "__main__":
    main()
