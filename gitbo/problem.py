"""The optimisation problem as every method sees it: a batch black box plus its fixed facts.

One `Problem` per ``(patient, seed)`` for E2, or per ``(dimension, seed)`` for E1. Every method —
SAMO-GIT-BO and all baselines — takes the same object, so they share the black box, the
reference point and the initial design, and none of them special-cases the experiment.

- ``evaluate(X)``: ``(n, dimension)`` in ``[0,1]^dimension`` -> ``(n, 3)`` rows of
  ``(f1 TIR, f2 CV, c TBR)``. For E2 this is the cache over `evaluate_raw`, in parallel.
- ``reference_point``: decision 7, in the maximisation space ``(f1, -f2)`` of `hypervolume.py`.
  Fixed when the problem is built, identical for every method, never recomputed.
- `initial_design`: the seeded LHS design every BO method starts from (SPEC §3.2 line 1).
- ``anchor``: an optional known point (e.g. the protocol the method's safety fallback evaluates)
  placed first in **every** method's design, so no method gets a good point the others must
  search for. `simglucose_problem` takes it as an argument.
- ``tau``: the feasibility threshold for this problem (E2: 0.04; E1 scales its constraint to it).
- ``scenario_id``, ``sim_version``: the provenance written into every row; ``None`` means E2's
  (`scenario.SCENARIO_ID`, the simglucose SHA). E1 sets its own (`harness.py`).
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import qmc

from gitbo import cache
from gitbo.feasibility import TAU
from gitbo.hypervolume import reference_point as hv_reference_point

PATIENTS = ("adult#001", "adult#002", "adult#003")
REFERENCE_SEEDS = range(5)


@dataclass(frozen=True)
class Problem:
    name: str  # the results ``patient`` column: "adult#001", or e.g. "synthetic" for E1
    seed: int
    dimension: int
    evaluate: Callable[[np.ndarray], np.ndarray]
    reference_point: np.ndarray
    scenario_id: str | None = None  # None: the current `scenario.SCENARIO_ID` (E2)
    sim_version: str | None = None  # None: `cache.SIM_VERSION`, the simglucose SHA (E2)
    tau: float = TAU
    anchor: np.ndarray | None = None  # evaluated first by every method, if set


def initial_design(n: int, dimension: int, seed: int, anchor: np.ndarray | None = None) -> np.ndarray:
    """``n`` seeded, scrambled Latin-hypercube points in ``[0,1]^dimension``, shared by all BO methods.

    With an ``anchor``, it is the first point and the remaining ``n - 1`` are the LHS.
    """
    if anchor is None:
        return qmc.LatinHypercube(d=dimension, seed=np.random.default_rng([seed, n, dimension])).random(n)
    lhs = qmc.LatinHypercube(d=dimension, seed=np.random.default_rng([seed, n - 1, dimension])).random(n - 1)
    return np.vstack([np.asarray(anchor, dtype=float).reshape(1, dimension), lhs])


def default_reference_point(patient: str, n_jobs: int = -1) -> np.ndarray:
    """Decision 7 for E2: from the default protocol's objectives, mean over seeds 0–4.

    Evaluated through the cache (5 runs per patient, once). The rule, fixed on 9 Oct: TIR x 0.9
    and CV x 1.1, per patient, averaged over the 5 seeds, anchored on the plain default protocol
    (not the CF 1.5x fallback). Hypervolume counts feasible points only.
    """
    x0 = np.full(32, 0.5)
    Y = np.array([cache.evaluate_batch(x0[None], patient, s, n_jobs=1)[0] for s in REFERENCE_SEEDS])
    f1, f2, _ = Y.mean(axis=0)
    return hv_reference_point(f1, f2)


def simglucose_problem(patient: str, seed: int, n_jobs: int = -1,
                       reference_point: np.ndarray | None = None,
                       anchor: np.ndarray | None = None) -> Problem:
    """E2: one virtual patient at one sensor seed, D = 32, through the cache.

    ``n_jobs`` parallelises batch evaluations within the run; when many runs share the machine,
    pass ``n_jobs=1`` and parallelise across runs instead (and set ``torch.set_num_threads(1)``).
    """
    ref = default_reference_point(patient) if reference_point is None else np.asarray(reference_point)

    def evaluate(X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return cache.evaluate_batch(X, patient, seed, n_jobs=n_jobs if len(X) > 1 else 1)

    return Problem(name=patient, seed=seed, dimension=32, evaluate=evaluate, reference_point=ref,
                   anchor=anchor)
