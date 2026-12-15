"""Bank of full replicates of every shared problem, with what truncated runs see.

Because a truncated replicate is a prefix of the full one (problems.py), one
full run gives every level of a coupled replicate: the metric at each
checkpoint and, for the learned proxy, loss-curve features available at each
checkpoint.  Simulations resample rows of the bank, i.e. they treat the
bank's empirical distribution as the true distribution of a replicate (an
exact model for error-rate checks; an approximation of the real problem for
cost numbers -- spot-checked against live runs in live_check.py).

    uv run python research/efficiency/multifidelity/bank.py [--runs 1500]

writes research/efficiency/multifidelity/bank.npz (about 2 minutes).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from problems import PROBLEMS  # noqa: E402

BANK = HERE / "bank.npz"


def level_costs(prob):
    """Cost (procedure steps) of a replicate truncated at each checkpoint."""
    return np.array([h + prob.eval_cost * (k + 1) for k, h in enumerate(prob.checkpoints)])


def curve_features(trace, checkpoints):
    """Features of the loss curve observable at each checkpoint (shape K x 2):
    mean loss over the last 20% of steps before the checkpoint, and its
    change over that window (a slope)."""
    c = np.asarray(trace.curve)
    out = []
    for h in checkpoints:
        w = max(2, h // 5)
        seg = c[h - w : h]
        half = len(seg) // 2
        out.append([seg.mean(), seg[half:].mean() - seg[:half].mean()])
    return np.array(out)


def build(runs: int):
    data = {}
    for name, prob in PROBLEMS.items():
        for v in ("healthy", "broken"):
            ss = np.random.SeedSequence([20261215, list(PROBLEMS).index(name), int(v == "broken")])
            seeds = ss.spawn(runs)
            M, F = [], []
            for s in seeds:
                tr = prob.run(np.random.default_rng(s), v)
                M.append(tr.metric)
                F.append(curve_features(tr, prob.checkpoints))
            data[f"{name}/{v}/metric"] = np.array(M)
            data[f"{name}/{v}/feat"] = np.array(F)
            print(name, v, np.array(M)[:, -1].mean(), flush=True)
        data[f"{name}/cost"] = level_costs(prob)
    np.savez_compressed(BANK, **data)


def load():
    if not BANK.exists():
        raise SystemExit(f"{BANK} missing: run bank.py first")
    return dict(np.load(BANK))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1500)
    build(ap.parse_args().runs)
