"""E1: the synthetic benchmark. DIMENSION IS AN ARGUMENT, NEVER A CONSTANT.

E1 carries the algorithmic claim (SPEC §7, Amendment 6)
--------------------------------------------------------
============  ==============================================================================
Item          Specification
============  ==============================================================================
Problem       BoTorch ``C2DTLZ2(dim=D, num_objectives=2)``: two objectives, one constraint,
              evaluations in microseconds
Dimensions    **D = 30 and D = 100** (decision 13)
Methods       SAMO-GIT-BO, Sobol, qNEHVI, qParEGO (Amendment 6)
Budget        n0 = 20 (the anchor + 19 LHS) + 100 iterations, as E2
Seeds         0–4
Platform      Colab Pro
============  ==============================================================================

Why D = 100 is not optional
---------------------------
GIT-BO's demonstrated regime is D = 100–500. Our simglucose application sits at D = 32, *below*
it. Without D = 100 we have no evidence in the regime the method claims to serve (Amendment 1).

Mapping onto our conventions (Amendment 6)
------------------------------------------
BoTorch minimises both objectives and calls a point feasible when its slack is ``>= 0``. Every
method here maximises ``f1``, minimises ``f2`` and treats ``c <= tau = 0.04`` as feasible, so::

    f1 = -obj0          (maximise)
    f2 =  obj1          (minimise)
    c  = 0.04 - slack   (feasible  <=>  slack >= 0  <=>  c <= 0.04)

The hypervolume reference point is BoTorch's ``(1.1, 1.1)`` in minimisation space, i.e.
``(-1.1, -1.1)`` in the ``(f1, -f2)`` maximisation space of `hypervolume.py`. Fixed, never recomputed.

The anchor
----------
On 1,024 scrambled Sobol points no point was feasible, at D = 30 or D = 100: C2DTLZ2's feasible
set hugs its Pareto front, and random points sit at ``g ~ (D - 1) / 12``. So, as in E2, every
method evaluates a known-feasible **anchor** first, which the method's safety filter also falls back
to. It is deliberately **not** Pareto-optimal: ``x0 = 0.5`` and the ``D - 1`` distance variables at
``0.5 +- delta`` (alternating signs), with ``delta`` chosen so ``1 + g = 0.85 * sqrt(2)``, which puts
the anchor at ``obj = (0.85, 0.85)``, inside the feasible disc of radius ``0.2 * sqrt(2)`` around
``(1/sqrt(2), 1/sqrt(2))`` (slack ~0.039), and dominated by the front point ``(0.707, 0.707)``.

The shifted variant, ``c2dtlz2s`` — the E1 problem from Amendment 7
-------------------------------------------------------------------
C2DTLZ2's distance-variable optimum, 0.5, is the box centre, which is also where the observations'
centroid (GIT-BO's ``x_ref``) sits, so plain C2DTLZ2 rewards centroid-based candidates. ``c2dtlz2s``
uses ``g = sum_i (x_i - c_i)^2`` over the ``D - 1`` distance variables, ``c_i ~ U[0.25, 0.75]``, drawn
once from ``default_rng(447)`` (99 draws; dimension ``D`` takes the first ``D - 1``). ``x_0``, the
constraint, the mapping, the reference point and the anchor construction (around ``c``) are
unchanged. It is evaluated in NumPy (`_c2dtlz2_shifted`): DTLZ2's objectives with that ``g``, and
BoTorch 0.18.1's C2DTLZ2 slack for M = 2, ``-min(min1, min2)`` with ``r = 0.2``. (BoTorch itself
refuses the shifted inputs ``x_i - c_i + 0.5``, which can leave [0, 1].) With every ``c_i = 0.5`` it
equals BoTorch's C2DTLZ2 to rounding (`test_harness.py`).
``c2dtlz2`` runs stay in the repository but are not used for claims.
"""

from pathlib import Path

import botorch
import numpy as np
import torch
from botorch.test_functions.multi_objective import C2DTLZ2

from gitbo.feasibility import TAU
from gitbo.problem import Problem

PROBLEM = "c2dtlz2"
SCENARIO_ID = "c2dtlz2-v1"
SHIFTED = "c2dtlz2s"
SCENARIOS = {PROBLEM: SCENARIO_ID, SHIFTED: "c2dtlz2-shifted-v1"}
SHIFT_SEED, SHIFT_DRAWS = 447, 99
SIM_VERSION = f"botorch-{botorch.__version__}"  # "botorch-0.18.1" under the pins
REFERENCE_POINT = np.array([-1.1, -1.1])
"""In the (f1, -f2) maximisation space: BoTorch's (1.1, 1.1) for DTLZ2 in minimisation space."""
ANCHOR_OBJECTIVE = 0.85
"""The anchor sits at obj = (0.85, 0.85): feasible, and dominated by the front."""


def shift(dimension: int) -> np.ndarray:
    """``c``: the ``dimension - 1`` distance-variable optima of ``c2dtlz2s`` (Amendment 7)."""
    if not 3 <= dimension <= SHIFT_DRAWS + 1:
        raise ValueError(f"c2dtlz2s is defined for 3 <= dimension <= {SHIFT_DRAWS + 1}")
    return np.random.default_rng(SHIFT_SEED).uniform(0.25, 0.75, size=SHIFT_DRAWS)[:dimension - 1]


def _centre(dimension: int, name: str) -> np.ndarray:
    """The distance-variable optimum: 0.5 for ``c2dtlz2``, ``shift(dimension)`` for ``c2dtlz2s``."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown E1 problem {name!r}; E1 is one of {sorted(SCENARIOS)}")
    return np.full(dimension - 1, 0.5) if name == PROBLEM else shift(dimension)


def anchor_point(dimension: int, name: str = PROBLEM) -> np.ndarray:
    """The deterministic, feasible, non-Pareto-optimal anchor in ``[0,1]^dimension``."""
    if dimension < 3:
        raise ValueError("C2DTLZ2 with 2 objectives needs dimension >= 3")
    g = ANCHOR_OBJECTIVE * np.sqrt(2.0) - 1.0
    delta = np.sqrt(g / (dimension - 1))
    x = np.full(dimension, 0.5)
    x[1:] = _centre(dimension, name) + delta * (-1.0) ** np.arange(dimension - 1)
    return x


def c2dtlz2_evaluate(X: np.ndarray, dimension: int, name: str = PROBLEM) -> np.ndarray:
    """``(n, dimension)`` -> ``(n, 3)`` rows of ``(f1, f2, c)`` under the mapping above."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != dimension:
        raise ValueError(f"expected X (n, {dimension}), got {X.shape}")
    if name != PROBLEM:
        obj, slack = _c2dtlz2_shifted(X, _centre(dimension, name))
        return np.column_stack([-obj[:, 0], obj[:, 1], TAU - slack])
    prob = C2DTLZ2(dim=dimension, num_objectives=2)
    Xt = torch.tensor(X, dtype=torch.float64)
    with torch.no_grad():
        obj = prob.evaluate_true(Xt).numpy()
        slack = prob.evaluate_slack_true(Xt).numpy().min(axis=1)
    return np.column_stack([-obj[:, 0], obj[:, 1], TAU - slack])


def _c2dtlz2_shifted(X: np.ndarray, c: np.ndarray, r: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """C2DTLZ2 (M = 2) with ``g = sum (x_i - c_i)^2``: objectives ``(n, 2)`` and slack ``(n,)``."""
    g = ((X[:, 1:] - c) ** 2).sum(axis=1)
    f = (1 + g)[:, None] * np.column_stack([np.cos(X[:, 0] * np.pi / 2), np.sin(X[:, 0] * np.pi / 2)])
    min1 = np.minimum((f[:, 0] - 1) ** 2 + f[:, 1] ** 2 - r ** 2, (f[:, 1] - 1) ** 2 + f[:, 0] ** 2 - r ** 2)
    min2 = ((f - 1 / np.sqrt(2)) ** 2 - r ** 2).sum(axis=1)
    return f, -np.minimum(min1, min2)


def synthetic_problem(dimension: int, seed: int, name: str = PROBLEM) -> Problem:
    """The E1 `Problem` at ``dimension``: own name, scenario id, sim version and anchor.

    ``dimension`` is an argument. It does not become a constant inside this module.
    """
    anchor = anchor_point(dimension, name)  # also validates the name

    def evaluate(X: np.ndarray) -> np.ndarray:
        return c2dtlz2_evaluate(X, dimension, name)

    return Problem(name=name, seed=seed, dimension=dimension, evaluate=evaluate,
                   reference_point=REFERENCE_POINT.copy(), scenario_id=SCENARIOS[name],
                   sim_version=SIM_VERSION, tau=TAU, anchor=anchor)


def run_e1(method: str, dimension: int, seed: int, budget: int, n_initial: int | None = None,
           anchor: str = "fallback", results_path: Path | None = None, device: str = "cpu",
           problem: str = PROBLEM) -> np.ndarray:
    """Run one ``(method, problem, dimension, seed)`` cell of E1 and append rows under contract 2.

    The anchor is always evaluated first (``anchor="fallback"``, as E2's ``--anchor fallback``):
    it is also the method's fallback, so E1 never reaches the simglucose `safety.fallback_protocol`.
    """
    from gitbo import baselines
    from gitbo.optimize import optimize

    if anchor != "fallback":
        raise ValueError("E1 always evaluates its anchor first; pass --anchor fallback")
    p = synthetic_problem(dimension, seed, problem)
    n_initial = baselines.N_INITIAL if n_initial is None else n_initial
    if method in ("sobol", "qnehvi", "qparego"):
        run = dict(sobol=baselines.sobol, qnehvi=baselines.qnehvi, qparego=baselines.qparego)[method]
        return run(p, budget, n_initial=n_initial, results_path=results_path)
    return optimize(p, method, budget, n_initial, results_path=results_path, device=device)
