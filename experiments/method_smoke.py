"""Smoke test of one SAMO-GIT-BO iteration's surrogate, subspace and acquisition path, timed.

Not the method (`optimize.py` is not written yet), and no results rows: `fake_evaluate`, 30 LHS
observations, D = 32. One iteration, per SPEC §3.2 lines 4-15 with P(feasible) = 1 as a
placeholder (no feasibility classifier yet, no hard filter):

    load       TabPFN v2 weights into memory (once per process)
    design     30 LHS points (`problem.initial_design`), evaluated with `fake_evaluate`
    scalarise  fresh simplex weights; augmented Chebyshev of (f1, -f2) (`scalarize.py`, the same
               computation as qParEGO)
    fit        TabPFN surrogates for f1, f2, c and the scalarised g (context only)
    gradients  mean_gradient of f1, f2 and c at the 30 observations
    subspace   stacked H over (f1, f2), r = 10, alignment against c's gradients
    candidates 5,000 at s = 0.2 around the centroid
    predict    mu_g, sigma_g at the 5,000 candidates (the transformer runs here)
    acquire    UCB x P(feasible) and the argmax

    .venv/bin/python experiments/method_smoke.py
"""

import time

import numpy as np
import torch

from gitbo.acquisition import acquisition, select
from gitbo.fake import fake_evaluate
from gitbo.problem import initial_design
from gitbo.scalarize import augmented_chebyshev, draw_weights
from gitbo.subspace import N_CANDIDATES, R_DEFAULT, SCALE, build_subspace, centroid, generate_candidates
from gitbo.surrogates import TabPFNSurrogate

N_OBS, DIM, SEED = 30, 32, 0


def run(m: int = N_CANDIDATES, n_obs: int = N_OBS, seed: int = SEED) -> tuple[dict, dict]:
    """One iteration. Returns (seconds per stage, what it produced)."""
    t, times = time.perf_counter(), {}

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        times[name] = now - t
        t = now

    TabPFNSurrogate()  # loads and caches the weights
    lap("load")
    X = initial_design(n_obs, DIM, seed)
    Y = np.array([fake_evaluate(x, "fake", seed) for x in X])
    lap("design")
    w = draw_weights(2, seed)
    g = augmented_chebyshev(Y[:, 0], Y[:, 1], w)  # larger is better
    lap("scalarise")
    s_f1, s_f2, s_c, s_g = (TabPFNSurrogate(seed=seed).fit(X, y) for y in (Y[:, 0], Y[:, 1], Y[:, 2], g))
    lap("fit")
    G1, G2, Gc = s_f1.mean_gradient(X), s_f2.mean_gradient(X), s_c.mean_gradient(X)
    lap("gradients")
    V, log = build_subspace([G1, G2], r=R_DEFAULT, mode="stacked", constraint_gradients=Gc)
    lap("subspace")
    Xc = generate_candidates(V, centroid(X), m=m, s=SCALE, rng=np.random.default_rng(seed), log=log)
    lap("candidates")
    mu, sd = s_g.predict_mean_std(Xc)
    lap("predict")
    i = select(Xc, acquisition(mu, sd, np.ones(len(Xc))))
    lap("acquire")
    times["total"] = sum(times.values())
    out = dict(weights=w, x_next=Xc[i], mu=mu[i], sigma=sd[i], g_best_observed=g.max(), **log)
    return times, out


def main() -> None:
    times, out = run()
    print(f"one iteration: {N_OBS} observations, {N_CANDIDATES:,} candidates, D = {DIM}, "
          f"torch threads {torch.get_num_threads()}")
    for k, v in times.items():
        print(f"  {k:<11}{v:8.3f} s")
    print(f"weights {np.round(out['weights'], 3)}; subspace_dim {out['subspace_dim']}; "
          f"top eigenvalues {np.round(out['top_eigenvalues'][:4], 3)}; "
          f"alignment {out['subspace_alignment']:.3f}; clipped {out['clipped_fraction']:.1%}")
    print(f"chosen: mu_g {out['mu']:.4f}, sigma_g {out['sigma']:.4f} (best observed g {out['g_best_observed']:.4f})")


if __name__ == "__main__":
    main()
