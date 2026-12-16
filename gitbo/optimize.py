"""The BO loop: SAMO-GIT-BO, the method under test, its variants, and GIT-BO-scalarized.

The algorithm (SPEC §3.2, Amendments 4 and 5)
---------------------------------------------
::

     1  D <- n0 = 20 points: the fallback anchor + 19 LHS, evaluated   # as the baselines
     3  for i = 1..I:
     4      w <- fresh simplex weights, seeded from (seed, method, i), logged
     5      g <- augmented Chebyshev of (f1, f2) under w            (scalarize.py, = qParEGO's)
     6      fit regressor on (X, g); fit classifier on (X, 1[c<=tau])
     7      G_k <- grad mu_k at the observations, k = f1, f2        (and c, for the alignment)
     8      H <- (1/K) sum_k G_k^T G_k / ||G_k||_F^2                (Amendment 5)
     9      V_r <- top-10 eigenvectors;  log subspace_dim, eigenvalues
    10      log alignment of V_r with the constraint's top gradient direction
    11      5,000 candidates clip(centroid + V_r z, 0, 1), z ~ U([-0.2, 0.2]^10)
    12      alpha <- (ucb - min ucb + eps) * P(feasible),  ucb = mu_g + 2.33 sigma_g
    13      refuse candidates with P(feasible) < delta = 0.5
    14      none left: evaluate the fallback; fallback_used
    15      else: argmax alpha (ties to the lowest index)
    16      evaluate, append the row (the run file is the checkpoint)

Methods (`METHODS`)
-------------------
==============================  ========================================================
``samo-gitbo``                  the method: TabPFN, A2 x P(feasible), A3 filter, stacked
``samo-gitbo-ab2-nofilter``     AB2: as the method, filter off (A2 still multiplies)
``samo-gitbo-ab1-gp``           AB1: GP regressors (mean gradients by autograd) and the GP
                                ``Phi((tau - mu_c)/sigma_c)`` for P(feasible); same subspace
                                and candidates, so only the surrogate changes
``samo-gitbo-v1-perobj``        V1: one subspace per objective, 2,500 candidates from each
``gitbo-scalarized``            the isolating baseline: GIT-BO on ``g``, nothing of A2/A3.
                                Subspace from the gradients of ``g``'s own surrogate (single
                                objective, as published); plain UCB argmax; ``c`` ignored
``<any of the above>-s1``       the same method with candidate scale ``s = 1.0``, the paper's
                                ``z ~ U([-1, 1]^r)``, instead of 0.2 (Amendment 7)
==============================  ========================================================

Every method logs contract 5 (``subspace_dim``, ``top_eigenvalues``, ``subspace_alignment``)
every iteration — GIT-BO-scalarized too, against the same TabPFN gradients of ``c``, so V2 can
compare them. Per-objective rows hold lists (one entry per objective) and the total dimension.

Determinism and resume
----------------------
Every random choice in iteration ``i`` (weights, candidates) is seeded from
``baselines._iteration_seed(seed, method, i)``, the baselines' scheme; TabPFN is deterministic and
the GP fit is seeded. On restart the evaluated points are read back from the run file and the run
continues at the next iteration, after checking the file starts with this run's initial design.
Rows are written only through `results.append_rows`, under `run.py`'s run lock.

Not done here: hypervolume (`hypervolume.py`) and the reference point (`problem.py`), computed once.
"""

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from gitbo.acquisition import acquisition, select, ucb
from gitbo.baselines import _iteration_seed, _load, nondominated_feasible
from gitbo.problem import Problem, initial_design
from gitbo.results import append_rows, run_path
from gitbo.safety import DELTA, choose, fallback_protocol
from gitbo.scalarize import augmented_chebyshev, draw_weights
from gitbo.subspace import N_CANDIDATES, R_DEFAULT, SCALE, build_subspace, centroid, generate_candidates

CHUNK = 1_000
"""TabPFN queries per forward pass: peak memory ~1.7 GB instead of ~2.9 GB (measured 13 Oct)."""


@dataclass(frozen=True)
class Config:
    surrogate: str = "tabpfn"     # "tabpfn" | "gp"
    safe: bool = True             # A2 (x P(feasible)) and, with `filter`, A3
    filter: bool = True           # A3, the hard filter at DELTA
    mode: str = "stacked"         # D1: "stacked" | "per_objective"; "scalar" = gradients of g
    scale: float = SCALE          # candidate half-width s: 0.2 (code), or 1.0 (paper) for "-s1"


METHODS: dict[str, Config] = {
    "samo-gitbo": Config(),
    "samo-gitbo-ab2-nofilter": Config(filter=False),
    "samo-gitbo-ab1-gp": Config(surrogate="gp"),
    "samo-gitbo-v1-perobj": Config(mode="per_objective"),
    "gitbo-scalarized": Config(safe=False, filter=False, mode="scalar"),
}
SCALE_PAPER = 1.0
"""The GIT-BO paper's z ~ U([-1, 1]^r) (Amendment 7): the "-s1" variants of every method above."""
METHODS |= {f"{m}-s1": replace(cfg, scale=SCALE_PAPER) for m, cfg in METHODS.items()}


@dataclass
class Step:
    """One proposal: the point, the contract 2/5 fields, and seconds per stage."""

    x: np.ndarray
    fields: dict
    times: dict = field(default_factory=dict)


def _regressor(cfg: Config, seed: int, device: str = "cpu"):
    from gitbo.surrogates import GPSurrogate, TabPFNSurrogate
    return (TabPFNSurrogate(device=device, seed=seed, chunk=CHUNK) if cfg.surrogate == "tabpfn"
            else GPSurrogate(seed=seed))


def propose(X: np.ndarray, Y: np.ndarray, cfg: Config, s: int, fallback: np.ndarray,
            device: str = "cpu") -> Step:
    """One iteration of SPEC §3.2 lines 4–15 on the observations ``(X, Y)``, seed ``s``.

    ``device`` is where the TabPFN regressors and classifier run (Amendment 6); the GP stays on CPU.
    """
    from gitbo.feasibility import FeasibilityModel, GPFeasibility
    from gitbo.surrogates import TabPFNSurrogate

    t, times = time.perf_counter(), {}

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        times[name] = now - t
        t = now

    w = draw_weights(2, s)
    g = augmented_chebyshev(Y[:, 0], Y[:, 1], w)
    s_g = _regressor(cfg, s, device).fit(X, g)
    feas = None
    if cfg.safe:
        feas = (FeasibilityModel(device=device, seed=s, chunk=CHUNK) if cfg.surrogate == "tabpfn"
                else GPFeasibility(seed=s)).fit(X, Y[:, 2])
    lap("fit")

    if cfg.mode == "scalar":
        G = [s_g.mean_gradient(X)]
    else:
        G = [_regressor(cfg, s, device).fit(X, Y[:, k]).mean_gradient(X) for k in (0, 1)]
    if cfg.surrogate == "gp":
        Gc = feas._gp.mean_gradient(X)
    else:
        Gc = TabPFNSurrogate(device=device, seed=s, chunk=CHUNK).fit(X, Y[:, 2]).mean_gradient(X)
    lap("gradients")

    mode = "per_objective" if cfg.mode == "per_objective" else "stacked"
    V, log = build_subspace(G, r=R_DEFAULT, mode=mode, constraint_gradients=Gc)
    lap("subspace")

    rng, x_ref = np.random.default_rng(s), centroid(X)
    if mode == "stacked":
        Xc = generate_candidates(V, x_ref, m=N_CANDIDATES, s=cfg.scale, rng=rng, log=log)
        clipped = log["clipped_fraction"]
    else:  # V1: an equal share of the candidates from each objective's subspace
        parts, clipped = [], []
        for Vk in V:
            lk = {}
            parts.append(generate_candidates(Vk, x_ref, m=N_CANDIDATES // len(V), s=cfg.scale, rng=rng, log=lk))
            clipped.append(lk["clipped_fraction"])
        Xc = np.vstack(parts)
    lap("candidates")

    mu, sd = s_g.predict_mean_std(Xc)
    p = feas.predict_proba(Xc) if cfg.safe else None
    lap("predict")

    if cfg.safe:
        c = choose(Xc, acquisition(mu, sd, p), p, DELTA if cfg.filter else None, fallback)
        x, p_x, filtered, fallback_used = c.x, c.p_feasible, c.filtered, c.fallback_used
    else:
        i = select(Xc, ucb(mu, sd))
        x, p_x, filtered, fallback_used = Xc[i].copy(), None, None, None
    lap("acquire")

    dim, align = log["subspace_dim"], log["subspace_alignment"]
    if not np.all(np.isfinite(np.asarray(align, dtype=float))):
        align = None  # the constraint had no gradient at all; the writer stores no NaN
    fields = dict(weight_vector=w, subspace_dim=int(np.sum(dim)),
                  top_eigenvalues=log["top_eigenvalues"], subspace_alignment=align,
                  p_feasible=p_x, filtered=filtered, n_candidates=len(Xc), fallback_used=fallback_used)
    info = dict(clipped=clipped, single_class=getattr(feas, "single_class", None),
                zero_gradient=log["zero_gradient_objectives"])
    return Step(x, fields | {"_info": info}, times)


def optimize(problem: Problem, method: str, budget: int, n_initial: int,
             results_path: Path | None = None, verbose: bool = True, device: str = "cpu") -> np.ndarray:
    """Run one ``method`` cell on ``problem``: ``n_initial`` design points, then ``budget`` iterations.

    Appends one row per evaluation to the run file and resumes from it. Returns the
    non-dominated feasible set. ``device`` is passed to every TabPFN model (default CPU, as E2 ran).
    """
    cfg = METHODS[method]
    path = Path(results_path or run_path(method, problem.name, problem.seed, problem.dimension))
    fallback = problem.anchor if problem.anchor is not None else fallback_protocol(problem.dimension)
    X, Y = _load(path, method, problem)
    X0 = initial_design(n_initial, problem.dimension, problem.seed, problem.anchor)
    k = min(len(X), n_initial)
    if not np.allclose(X[:k], X0[:k], atol=1e-12):
        raise RuntimeError(f"{path} does not start with this run's initial design "
                           f"(n_initial={n_initial}); refusing to resume")

    def append(xs, ys, first, wall, extra=None):
        append_rows([dict(method=method, patient=problem.name, seed=problem.seed,
                          dimension=problem.dimension, iteration=first + j, x=x, f1=y[0], f2=y[1],
                          c=y[2], wall_clock=wall, scenario_id=problem.scenario_id,
                          sim_version=problem.sim_version, **(extra or {}))
                     for j, (x, y) in enumerate(zip(xs, ys))], path)

    if len(X) < n_initial:
        t = time.perf_counter()
        Y_new = problem.evaluate(X0[len(X):])
        append(X0[len(X):], Y_new, len(X), (time.perf_counter() - t) / (n_initial - len(X)))
        X, Y = X0, np.vstack([Y, Y_new])

    for it in range(len(X), n_initial + budget):
        t = time.perf_counter()
        step = propose(X, Y, cfg, _iteration_seed(problem.seed, method, it), fallback, device)
        info = step.fields.pop("_info")
        t_eval = time.perf_counter()
        y = problem.evaluate(step.x[None, :])
        step.times["evaluate"] = time.perf_counter() - t_eval
        append(step.x[None, :], y, it, time.perf_counter() - t, step.fields)
        X, Y = np.vstack([X, step.x]), np.vstack([Y, y])
        if verbose:
            stages = " ".join(f"{k} {v:.1f}" for k, v in step.times.items())
            f = step.fields
            print(f"[{method} {problem.name} s{problem.seed}] it {it}: {stages} s | "
                  f"f1 {y[0, 0]:.3f} f2 {y[0, 1]:.3f} c {y[0, 2]:.3f} | P {f['p_feasible']} "
                  f"filtered {f['filtered']}/{f['n_candidates']} fallback {f['fallback_used']} | "
                  f"r {f['subspace_dim']} align {f['subspace_alignment']} clipped {info['clipped']}"
                  + (" | single-class context" if info["single_class"] else "")
                  + (f" | zero gradients {info['zero_gradient']}" if info["zero_gradient"] else ""),
                  flush=True)
    return nondominated_feasible(X, Y, problem.tau)
