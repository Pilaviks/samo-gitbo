"""Augmented Chebyshev scalarisation and the per-iteration weight draw.

Addition A1 (SPEC §3.1)
-----------------------
GIT-BO is single-objective. Two objectives are folded into one scalar by **augmented Chebyshev
scalarisation** with ``rho = 0.05``, under a **fresh weight vector drawn from the simplex each
iteration** — seeded, and recorded in the results row as ``weight_vector`` (contract 2).

Objectives are normalised before the max; the ideal point comes from the observed minima.

Constant
--------
``rho = 0.05`` (decision 12).

Direction convention
--------------------
The formal statement is ``maximise (f1, -f2)`` (SPEC §1.4): ``f1`` (time in range) is maximised
and ``f2`` (coefficient of variation) is minimised. **This module takes ``(f1, f2)`` as the
simulator returns them, converts once with `hypervolume.to_maximisation` to ``(f1, -f2)``, and
returns ``g`` to be MAXIMISED** — the orientation `acquisition.py` expects.

Same computation as the qParEGO baseline
----------------------------------------
Not reimplemented: this is BoTorch's ``get_chebyshev_scalarization`` on ``to_maximisation(f1, f2)``
with weights from ``sample_simplex``, exactly as `baselines._propose` builds qParEGO's objective,
so the two methods scalarise identically. BoTorch's ``alpha`` is our ``rho``. What it computes,
for the observed set ``Y`` (maximisation space) and weights ``w``::

    u_m(y) = (max_obs y_m - y_m) / (max_obs y_m - min_obs y_m)      # 0 at the observed best
    g(y)   = -( max_m w_m u_m(y) + rho * sum_m w_m u_m(y) )

``u`` is each objective normalised to ``[0, 1]`` over the observed range, measured from the
observed best — in minimisation terms (``-f1``, ``f2``) that is the **observed minima** as the
ideal point, as SPEC A1 states. ``g <= 0``, with 0 only at a point that is best in both.

Normalisation is over **all** observations, feasible or not, as in qParEGO. An objective with no
observed spread (all values equal) cannot be normalised and raises.
"""

from typing import Callable

import numpy as np

RHO: float = 0.05
"""Augmentation coefficient of the Chebyshev scalarisation (decision 12)."""


def draw_weights(n_objectives: int, seed: int) -> np.ndarray:
    """Draw one weight vector uniformly from the simplex. Returns ``(n_objectives,)``.

    Drawn fresh each iteration from a seeded generator, and logged in the results row: the
    weight is part of what produced that evaluation, and a Pareto front cannot be reconstructed
    without it. BoTorch ``sample_simplex(n_objectives, seed=seed)``, as qParEGO draws; the caller
    derives ``seed`` per iteration (`baselines._iteration_seed`), so a resumed run redraws the
    same weights.
    """
    import torch
    from botorch.utils.sampling import sample_simplex
    return sample_simplex(n_objectives, seed=int(seed), dtype=torch.float64).squeeze(0).numpy()


def scalarizer(weights: np.ndarray, f1_obs: np.ndarray, f2_obs: np.ndarray,
               rho: float = RHO) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The scalarisation for this iteration, normalised on the observed ``(f1, f2)``.

    Returns ``g(f1, f2) -> (n,)``, larger is better, usable on observations and on any other
    ``(f1, f2)`` (e.g. to score a point after it is evaluated) with the same normalisation.
    """
    import torch
    from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization

    from gitbo.hypervolume import to_maximisation
    w = np.asarray(weights, dtype=float)
    if w.shape != (2,) or (w < 0).any() or not np.isclose(w.sum(), 1.0):
        raise ValueError(f"weights must be a point on the 2-simplex, got {w}")
    Y = to_maximisation(f1_obs, f2_obs)
    if len(Y) == 0 or not np.isfinite(Y).all():
        raise ValueError("need at least one finite observation")
    if (np.ptp(Y, axis=0) <= 0).any():
        raise ValueError("an objective has no observed spread; it cannot be normalised")
    scal = get_chebyshev_scalarization(torch.tensor(w, dtype=torch.float64),
                                       torch.tensor(Y, dtype=torch.float64), alpha=rho)

    def g(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
        Yq = torch.tensor(to_maximisation(f1, f2), dtype=torch.float64)
        return scal(Yq).numpy()

    return g


def augmented_chebyshev(f1: np.ndarray, f2: np.ndarray, weights: np.ndarray,
                        rho: float = RHO) -> np.ndarray:
    """Scalarise the observed ``(f1, f2)`` under ``weights``, normalised on themselves. ``(n,)``.

    The training target ``g`` of SPEC §3.2 line 5: larger is better.
    """
    return scalarizer(weights, f1, f2, rho)(f1, f2)
