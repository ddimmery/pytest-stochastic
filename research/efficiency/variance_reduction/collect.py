"""Build replicate pools for the variance-reduction experiments.

For every problem and variant, ``N`` independent replicates (seed = index)
with, per replicate:

* ``final``             the plain statistic (identical to problems.py);
* ``cv_*``              candidate control variates: functions of the random
                        inputs only, with means given in ``CV_MEANS`` (exact,
                        or estimated off-line to +-``CV_EPS`` -- see below);
* ``alt_*``             replacement statistics with the same expectation
                        (Rao-Blackwellised MCMC; moons with other test-set
                        sizes);
* ``anti_*``            the statistic on law-preserving transformed inputs
                        (antithetic partners);
* ``crn_*``             other versions of the code run on the *same* inputs
                        (common random numbers).

The extras (``anti_``, ``crn_``, ``alt_``) are computed for the first
``N_EXTRA`` replicates only.

    uv run python research/efficiency/variance_reduction/collect.py

Writes ``pools/<problem>.npz`` (about 4 minutes in total).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from vr_problems import VR, LinReg, Metropolis, Moons, make_moons

HERE = Path(__file__).resolve().parent
POOLS = HERE / "pools"
N = 2000
N_EXTRA = 400

# ---------------------------------------------------------------------------
# Moons: a fixed reference network, and its true accuracy
# ---------------------------------------------------------------------------

REF_SEED = 987654321


def moons_reference():
    m = Moons()
    return m.train(m.draw(np.random.default_rng(REF_SEED)))


def moons_ref_accuracy(n_points=10_000_000, chunk=500_000, seed=42):
    """Off-line estimate of the reference net's true accuracy (cheap: no training).

    Returns (mean, eps) with an empirical-Bernstein-free, simple Hoeffding
    radius at confidence 1 - 1e-6, which is what the CV mean shift uses.
    """
    m = Moons()
    ref = moons_reference()
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_points // chunk):
        x, lab = make_moons(chunk, rng)
        hits += int(np.sum(m.predict(ref, x) == lab))
    mean = hits / n_points
    eps = np.sqrt(np.log(2 / 1e-6) / (2 * n_points))
    return mean, eps


def moons_pool(variant):
    m = Moons()
    ref = moons_reference()
    out: dict[str, list] = {}

    def put(k, v):
        out.setdefault(k, []).append(v)

    for i in range(N):
        rng = np.random.default_rng(i)
        inp = m.draw(rng)
        w = m.train(inp, lr=0.5 if variant == "healthy" else 0.005)
        put("final", m.accuracy(w, inp["xt"], inp["lt"]))
        put("cv_label_frac", float(inp["labels"].mean()))
        put("cv_w1_sq", min(3.0, float(np.mean(inp["w1"] ** 2))))
        put("cv_w2_sq", min(3.0 / 16, float(np.mean(inp["w2"] ** 2))))
        put("cv_test_label_frac", float(inp["lt"].mean()))
        put("cv_ref_test_acc", m.accuracy(ref, inp["xt"], inp["lt"]))
        put("cv_ref_train_acc", m.accuracy(ref, inp["x"], inp["labels"]))
        if i >= N_EXTRA:
            continue
        # nested MC over the evaluation set: same trained weights, other test sets
        erng = np.random.default_rng([i, 7])
        for nt in (100, 500, 20000):
            xt, lt = make_moons(nt, erng)
            put(f"alt_ntest_{nt}", m.accuracy(w, xt, lt))
        xt, lt = make_moons(200_000, erng)
        put("alt_ntest_200000", m.accuracy(w, xt, lt))
        if variant != "healthy":
            continue
        # antithetic partners (law-preserving input maps)
        flip_init = dict(inp, w1=-inp["w1"], w2=-inp["w2"])
        put("anti_init_sign", m.final(flip_init, variant))
        # reflect the training noise about each moon: x -> 2 * clean - x
        rng2 = np.random.default_rng(i)
        labels = rng2.integers(0, 2, size=m.n_train)
        angle = rng2.uniform(0.0, np.pi, size=m.n_train)
        cx = np.where(labels == 0, np.cos(angle), 1.0 - np.cos(angle))
        cy = np.where(labels == 0, np.sin(angle), 0.5 - np.sin(angle))
        clean = np.stack([cx, cy], axis=1)
        put("anti_train_noise", m.final(dict(inp, x=2 * clean - inp["x"]), variant))
        # common random numbers: other versions of the code on the same inputs
        put("crn_lr045", m.final(inp, lr=0.45))
        put("crn_float32", m.final(inp, lr=0.5, dtype=np.float32))
        put("crn_broken", m.final(inp, "broken"))
    return {k: np.array(v) for k, v in out.items()}


def linreg_pool(variant):
    p = LinReg()
    out: dict[str, list] = {}

    def put(k, v):
        out.setdefault(k, []).append(v)

    for i in range(N):
        inp = p.draw(np.random.default_rng(i))
        put("final", p.final(inp, variant))
        put("cv_noise_sq_mean", float(np.mean(inp["eps"] ** 2)))
        put("cv_x_sq_mean", float(np.mean(inp["x"] ** 2)))
        put("cv_surrogate", min(1.0, p.surrogate(inp)))
        if i >= N_EXTRA or variant != "healthy":
            continue
        put("anti_noise_sign", p.final(dict(inp, eps=-inp["eps"]), variant))
        rev = dict(x=inp["x"][::-1], eps=inp["eps"][::-1])
        put("anti_reverse_order", p.final(rev, variant))
        put("crn_lr0018", p.final(inp, lr=0.018))
        put("crn_broken", p.final(inp, "broken"))
    return {k: np.array(v) for k, v in out.items()}


def metropolis_pool(variant):
    p = Metropolis()
    out: dict[str, list] = {}

    def put(k, v):
        out.setdefault(k, []).append(v)

    for i in range(N):
        inp = p.draw(np.random.default_rng(i))
        s = p.stats(inp, variant)
        put("final", s["final"])
        put("alt_rb", s["rb"])
        put("bad_cv_right_frac", s["right_frac"])
        put("cv_prop_mean", float(np.clip(np.mean(inp["z"]), -0.1, 0.1)))
        put("cv_log_u", float(np.clip(np.mean(np.log(inp["u"])), -1.1, -0.9)))
        if i >= N_EXTRA or variant != "healthy":
            continue
        put("anti_prop_sign", p.final(dict(inp, z=-inp["z"]), variant))
        put("anti_uniform", p.final(dict(inp, u=1.0 - inp["u"]), variant))
        put("crn_step14", p.final(inp, step_size=1.4))
        put("crn_broken", p.final(inp, "broken"))
    return {k: np.array(v) for k, v in out.items()}


def cv_means():
    """Means of the control variates (exact unless stated)."""
    from scipy import integrate, stats

    def clipped_chi2_mean(k, cap, scale):
        # E[min(chi2_k / k * scale, cap * scale)]
        f = lambda t: min(t / k, cap) * stats.chi2.pdf(t, k)  # noqa: E731
        return integrate.quad(f, 0, np.inf, limit=200)[0] * scale

    ref_mean, ref_eps = moons_ref_accuracy()
    # mean of clip(mean(z), -0.1, 0.1) with mean(z) ~ N(0, 1/8000): symmetric -> 0
    # mean of clip(mean(log u), -1.1, -0.9): mean(log u) has mean -1, sd 1/sqrt(8000),
    # and is symmetric only approximately; the clip is 9 sd away (prob < 1e-18), so
    # the clipped mean equals -1 to far below any tolerance.
    return {
        "moons_mlp": {
            "cv_label_frac": (0.5, 0.0),
            "cv_w1_sq": (clipped_chi2_mean(32, 3.0, 1.0), 0.0),
            "cv_w2_sq": (clipped_chi2_mean(16, 3.0, 1.0 / 16), 0.0),
            "cv_test_label_frac": (0.5, 0.0),
            "cv_ref_test_acc": (ref_mean, ref_eps),
            "cv_ref_train_acc": (ref_mean, ref_eps),
        },
        "linreg_sgd": {
            "cv_noise_sq_mean": (1.0, 0.0),
            "cv_x_sq_mean": (1.0, 0.0),
            # min(1, .) clip is ~50 sd away: exact to far below tolerance
            "cv_surrogate": (LinReg().surrogate_mean(), 0.0),
        },
        "metropolis_mean": {
            "cv_prop_mean": (0.0, 0.0),
            "cv_log_u": (-1.0, 1e-12),
        },
    }


#: Declared ranges of the control variates (checked by ``anytime.py``).
CV_BOUNDS = {
    "cv_label_frac": (0.0, 1.0),
    "cv_w1_sq": (0.0, 3.0),
    "cv_w2_sq": (0.0, 3.0 / 16),
    "cv_test_label_frac": (0.0, 1.0),
    "cv_ref_test_acc": (0.0, 1.0),
    "cv_ref_train_acc": (0.0, 1.0),
    "cv_noise_sq_mean": (0.0, 3.0),  # mean of 6400 chi2_1: 3 is > 40 sd out
    "cv_x_sq_mean": (0.0, 3.0),
    "cv_surrogate": (0.0, 1.0),
    "cv_prop_mean": (-0.1, 0.1),
    "cv_log_u": (-1.1, -0.9),
}


def main():
    POOLS.mkdir(exist_ok=True)
    builders = {
        "moons_mlp": moons_pool,
        "linreg_sgd": linreg_pool,
        "metropolis_mean": metropolis_pool,
    }
    means = cv_means()
    for name, build in builders.items():
        arrays = {}
        for variant in ("healthy", "broken"):
            t = time.time()
            pool = build(variant)
            print(f"{name} {variant}: {time.time() - t:.0f}s", flush=True)
            arrays.update({f"{variant}/{k}": v for k, v in pool.items()})
        for k, (mu, eps) in means[name].items():
            arrays[f"mean/{k}"] = np.array([mu, eps])
        np.savez(POOLS / f"{name}.npz", **arrays)
    assert set(VR) == set(builders)


if __name__ == "__main__":
    main()
