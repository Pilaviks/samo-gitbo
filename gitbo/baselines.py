"""Baselines: Sobol, qNEHVI, qParEGO, GIT-BO-scalarized.

The four baselines (decision 14, SPEC §6)
------------------------------------------
============================  =============================================================
Baseline                      What it establishes
============================  =============================================================
``Sobol``                     the floor. If it is not last, suspect a bug before believing
                              the result (figure check 2)
``qNEHVI``                    a strong multi-objective BO baseline
``qParEGO``                   scalarisation-based multi-objective BO
``GIT-BO-scalarized``         GIT-BO itself, scalarised — **the ablation that isolates our
                              contribution.** Any gap between this and SAMO-GIT-BO is what
                              A1, A2 and A3 actually bought
============================  =============================================================

TuRBO was cut to related work (decision 14).

Every baseline writes the same rows
-----------------------------------
Contract 2 applies unchanged: **one results schema for every method**, one row per evaluation,
appended, never overwritten. Fields that do not apply to a given baseline — ``subspace_dim``,
``subspace_alignment``, ``p_feasible``, ``fallback_used`` — are written as nulls, not omitted.
A method-specific schema makes the comparison figures a merge problem in week 4.

The hypervolume reference point is identical for all methods and is never recomputed
(decision 7). A baseline scored against its own reference point is not a comparison.

Implementation
--------------
Every baseline takes a `problem.Problem` (E2: `problem.simglucose_problem`; E1: the synthetic
benchmark), so all methods share the black box, the reference point and — for the BO baselines —
the seeded LHS initial design of ``n_initial`` points (`problem.initial_design`), followed by
``budget`` sequential iterations (q = 1). Rows go to the run's own file (`results.run_path`),
one per evaluation, ``iteration`` counting every evaluation from 0 (the initial design included).

- **Sobol**: the first ``n_initial + budget`` points of a seeded scrambled Sobol sequence.
- **qNEHVI**: BoTorch ``qLogNoisyExpectedHypervolumeImprovement`` (the numerically stable log
  form of qNEHVI) on independent GPs for ``(f1, -f2, c)``, maximising ``(f1, -f2)`` above the
  fixed reference point, with the constraint ``c - tau <= 0``.
- **qParEGO**: BoTorch ``qLogNoisyExpectedImprovement`` on an augmented Chebyshev scalarisation
  of ``(f1, -f2)`` under fresh simplex weights each iteration (BoTorch's ``alpha = 0.05`` equals
  our ``rho``), same constraint. The weights go in ``weight_vector``.

**Resume = rerun.** The run's results file is its checkpoint: on restart the evaluated points are
read back and the run continues at the next iteration. Every random choice in iteration ``i``
(GP fitting restarts, MC samples, acquisition restarts, ParEGO weights) is seeded from
``(seed, method, i)``, so an interrupted-and-resumed run equals an uninterrupted one. A resume
refuses a file whose points, ``n_initial``, scenario or simulator differ from this run's.

**No crash loop.** Because iteration ``i`` is deterministic, an error in GP fitting or acquisition
would repeat at every restart. So a failed iteration is retried once with a perturbed seed, and if
that fails too the iteration evaluates a seeded uniform-random point, with a warning. A stuck run
is worse than one random step in a hundred.

If the `Problem` has an ``anchor`` (the point the method's safety fallback evaluates), every
baseline evaluates it first, Sobol included, so the comparison gives no method a free point.
"""

import time
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.acquisition.objective import GenericMCObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
from botorch.utils.sampling import sample_simplex
from gpytorch.mlls import SumMarginalLogLikelihood
from scipy.stats import qmc

from gitbo import scenario
from gitbo.cache import SIM_VERSION
from gitbo.feasibility import TAU
from gitbo.hypervolume import to_maximisation
from gitbo.problem import Problem, initial_design, simglucose_problem
from gitbo.results import append_rows, decode, read_results, run_path

N_INITIAL: int = 20
"""Initial design size; must equal the method's ``n0``."""

DTYPE = torch.float64


@dataclass(frozen=True)
class AcqOptions:
    """Acquisition settings, identical for qNEHVI and qParEGO."""

    num_restarts: int = 10
    raw_samples: int = 512
    mc_samples: int = 128
    maxiter: int = 200


def _iteration_seed(seed: int, method: str, iteration: int) -> int:
    return int(np.random.SeedSequence([seed, zlib.crc32(method.encode()), iteration]).generate_state(1)[0])


def nondominated_feasible(X: np.ndarray, Y: np.ndarray, tau: float = TAU) -> np.ndarray:
    """The feasible points no other feasible point dominates in (max f1, min f2)."""
    X, Y = np.asarray(X), np.asarray(Y)
    X, F = X[Y[:, 2] <= tau], to_maximisation(Y[Y[:, 2] <= tau, 0], Y[Y[:, 2] <= tau, 1])
    if len(F) == 0:
        return X
    ge = np.all(F[None, :, :] >= F[:, None, :], axis=2)  # ge[i, j]: j is at least as good as i
    gt = np.any(F[None, :, :] > F[:, None, :], axis=2)
    return X[~np.any(ge & gt, axis=1)]


def _load(path: Path, method: str, problem: Problem) -> tuple[np.ndarray, np.ndarray]:
    """The points this run has already evaluated, from its own results file."""
    if not path.exists():
        return np.empty((0, problem.dimension)), np.empty((0, 3))
    df = read_results(path)
    same = (df.method == method) & (df.patient == problem.name) & (df.seed == problem.seed) & (
        df.dimension == problem.dimension)
    if not same.all():
        raise RuntimeError(f"{path} holds rows of another run")
    if list(df.iteration) != list(range(len(df))):
        raise RuntimeError(f"{path}: iterations are not 0..{len(df) - 1}; refusing to resume")
    sid = problem.scenario_id or scenario.SCENARIO_ID
    if not ((df.scenario_id == sid) & (df.sim_version == (problem.sim_version or SIM_VERSION))).all():
        raise RuntimeError(f"{path} was produced under another scenario or simulator; refusing to resume")
    return np.stack(decode(df.x)), df[["f1", "f2", "c"]].to_numpy(dtype=float)


def _append(path: Path, method: str, problem: Problem, X: np.ndarray, Y: np.ndarray, first: int,
            wall_clock: float, weights: np.ndarray | None = None) -> None:
    append_rows([dict(method=method, patient=problem.name, seed=problem.seed,
                      dimension=problem.dimension, iteration=first + i, x=x, f1=y[0], f2=y[1],
                      c=y[2], wall_clock=wall_clock, weight_vector=weights,
                      scenario_id=problem.scenario_id, sim_version=problem.sim_version)
                 for i, (x, y) in enumerate(zip(X, Y))], path)


def sobol(problem: Problem, budget: int, n_initial: int = N_INITIAL,
          results_path: Path | None = None, chunk: int = 10) -> np.ndarray:
    """Sobol search over ``n_initial + budget`` points, evaluated ``chunk`` at a time in parallel."""
    method, n = "sobol", n_initial + budget
    path = Path(results_path or run_path(method, problem.name, problem.seed, problem.dimension))
    X_all = qmc.Sobol(d=problem.dimension, scramble=True, seed=problem.seed).random_base2(
        int(np.ceil(np.log2(n))))[:n]
    if problem.anchor is not None:
        X_all = np.vstack([np.reshape(problem.anchor, (1, -1)), X_all[:n - 1]])
    X, Y = _load(path, method, problem)
    if len(X) and not np.allclose(X, X_all[:len(X)], atol=1e-12):
        raise RuntimeError(f"{path} does not hold this run's Sobol points")
    for start in range(len(X), n, chunk):
        Xc = X_all[start:start + chunk]
        t = time.perf_counter()
        Yc = problem.evaluate(Xc)
        _append(path, method, problem, Xc, Yc, start, (time.perf_counter() - t) / len(Xc))
        X, Y = np.vstack([X, Xc]), np.vstack([Y, Yc])
    return nondominated_feasible(X, Y, problem.tau)


def _fit(X: np.ndarray, Y: np.ndarray) -> ModelListGP:
    """Independent GPs on (f1, -f2, c), each with BoTorch's default Standardize transform."""
    Xt = torch.tensor(X, dtype=DTYPE)
    Yt = torch.tensor(np.column_stack([Y[:, 0], -Y[:, 1], Y[:, 2]]), dtype=DTYPE)
    model = ModelListGP(*[SingleTaskGP(Xt, Yt[:, i:i + 1]) for i in range(3)])
    fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
    return model


def _propose(problem: Problem, method: str, X: np.ndarray, Y: np.ndarray, s: int,
             opts: AcqOptions) -> tuple[np.ndarray, np.ndarray | None]:
    """One acquisition step: the next point and, for qParEGO, its weights."""
    torch.manual_seed(s)
    model = _fit(X, Y)
    Xt = torch.tensor(X, dtype=DTYPE)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([opts.mc_samples]), seed=s)
    tau = problem.tau
    constraints = [lambda Z: Z[..., 2] - tau]  # feasible when <= 0
    weights = None
    if method == "qnehvi":
        acq = qLogNoisyExpectedHypervolumeImprovement(
            model, ref_point=torch.tensor(problem.reference_point, dtype=DTYPE),
            X_baseline=Xt, sampler=sampler, objective=IdentityMCMultiOutputObjective([0, 1]),
            constraints=constraints, prune_baseline=True)
    else:  # qparego
        w = sample_simplex(2, seed=s, dtype=DTYPE).squeeze(0)
        weights = w.numpy()
        scal = get_chebyshev_scalarization(
            w, torch.tensor(to_maximisation(Y[:, 0], Y[:, 1]), dtype=DTYPE))
        acq = qLogNoisyExpectedImprovement(
            model, X_baseline=Xt, sampler=sampler,
            objective=GenericMCObjective(lambda Z, X=None: scal(Z[..., :2])),
            constraints=constraints, prune_baseline=True)
    bounds = torch.stack([torch.zeros(problem.dimension, dtype=DTYPE),
                          torch.ones(problem.dimension, dtype=DTYPE)])
    cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=opts.num_restarts,
                            raw_samples=opts.raw_samples, options={"maxiter": opts.maxiter})
    return cand.detach().numpy().reshape(1, -1).clip(0.0, 1.0), weights


def _bo(problem: Problem, method: str, budget: int, n_initial: int, results_path: Path | None,
        opts: AcqOptions) -> np.ndarray:
    path = Path(results_path or run_path(method, problem.name, problem.seed, problem.dimension))
    X, Y = _load(path, method, problem)
    X0 = initial_design(n_initial, problem.dimension, problem.seed, problem.anchor)
    k = min(len(X), n_initial)
    if not np.allclose(X[:k], X0[:k], atol=1e-12):
        raise RuntimeError(f"{path} does not start with this run's initial design "
                           f"(n_initial={n_initial}); refusing to resume")
    if len(X) < n_initial:
        t = time.perf_counter()
        Y_new = problem.evaluate(X0[len(X):])
        _append(path, method, problem, X0[len(X):], Y_new, len(X),
                (time.perf_counter() - t) / (n_initial - len(X)))
        X, Y = X0, np.vstack([Y, Y_new])

    for it in range(len(X), n_initial + budget):
        t = time.perf_counter()
        s = _iteration_seed(problem.seed, method, it)
        try:
            x, weights = _propose(problem, method, X, Y, s, opts)
        except Exception as e:  # noqa: BLE001 — any failure here would otherwise repeat forever
            warnings.warn(f"{method} iteration {it}: {e!r}; retrying with a perturbed seed")
            try:
                x, weights = _propose(problem, method, X, Y, s + 1, opts)
            except Exception as e2:  # noqa: BLE001
                warnings.warn(f"{method} iteration {it}: {e2!r} again; evaluating a random point")
                x, weights = np.random.default_rng(s).random((1, problem.dimension)), None
        y = problem.evaluate(x)
        _append(path, method, problem, x, y, it, time.perf_counter() - t, weights)
        X, Y = np.vstack([X, x]), np.vstack([Y, y])
    return nondominated_feasible(X, Y, problem.tau)


def qnehvi(problem: Problem, budget: int, n_initial: int = N_INITIAL,
           results_path: Path | None = None, opts: AcqOptions = AcqOptions()) -> np.ndarray:
    """Constrained qNEHVI (log form) on ``problem``. Returns the non-dominated feasible set."""
    return _bo(problem, "qnehvi", budget, n_initial, results_path, opts)


def qparego(problem: Problem, budget: int, n_initial: int = N_INITIAL,
            results_path: Path | None = None, opts: AcqOptions = AcqOptions()) -> np.ndarray:
    """Constrained qParEGO on ``problem``. Returns the non-dominated feasible set."""
    return _bo(problem, "qparego", budget, n_initial, results_path, opts)


def _e2(patient: str, seed: int, dimension: int) -> Problem:
    if dimension != 32:
        raise ValueError("E2 (simglucose) is D = 32; E1 passes its own Problem")
    return simglucose_problem(patient, seed)


def run_sobol(patient: str, seed: int, budget: int, dimension: int, **kw) -> np.ndarray:
    """Sobol quasi-random search. The floor every other method must clear."""
    return sobol(_e2(patient, seed, dimension), budget, **kw)


def run_qnehvi(patient: str, seed: int, budget: int, dimension: int, **kw) -> np.ndarray:
    """qNEHVI (BoTorch), constrained to ``c <= tau``."""
    return qnehvi(_e2(patient, seed, dimension), budget, **kw)


def run_qparego(patient: str, seed: int, budget: int, dimension: int, **kw) -> np.ndarray:
    """qParEGO (BoTorch), constrained to ``c <= tau``."""
    return qparego(_e2(patient, seed, dimension), budget, **kw)


def run_gitbo_scalarized(patient: str, seed: int, budget: int, dimension: int) -> np.ndarray:
    """Published GIT-BO on a scalarised objective, without A2 and A3.

    The isolating ablation: same surrogate and same subspace, none of the safety machinery.
    Built from the method's components, not here.
    """
    raise NotImplementedError
