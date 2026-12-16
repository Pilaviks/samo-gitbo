"""Acquisition: UCB on the scalarised objective, multiplied by P(feasible).

The acquisition (SPEC §3.2 line 12)
-----------------------------------
::

    alpha(x) = [ mu_g(x) + beta * sigma_g(x) ] * P(feasible | x)

where ``g`` is the augmented Chebyshev scalarisation of ``(f1, f2)`` under this iteration's
weight vector (`scalarize.py`), and ``P(feasible | x)`` comes from the TabPFN classifier
(`feasibility.py`).

Constant
--------
``beta = 2.33`` (decision 10), exactly as published in GIT-BO.

GIT-BO's acquisition is **Upper Confidence Bound**, not Expected Improvement
----------------------------------------------------------------------------
This is easy to get wrong: describing the method we extend
incorrectly is the fastest way to lose a reviewer's trust on everything else. UCB is what the
paper uses and UCB is what this module implements.

**Deterministic** ``mu + beta * sigma`` with ``sigma`` in the units of ``y`` (Amendment 4): not the
upstream code's default sampling UCB (max of 512 normal draws), and not its unrescaled variance.

Orientation: larger is better
-----------------------------
Every input here is in **maximisation** orientation; this module never flips a sign. Callers
handle minimised quantities *before* the surrogate: ``f2`` (CV) enters as ``-f2`` via
`hypervolume.to_maximisation`, and the Chebyshev scalarisation of ``(f1, -f2)`` (BoTorch's
``get_chebyshev_scalarization``, as qParEGO uses it) returns a value to maximise. The constraint
``c`` is not an objective: it enters only through ``P(feasible)``.

Addition A2 — the multiplication is the safety argument
--------------------------------------------------------
Multiplying rather than penalising is what makes the guarantee legible: a point with
``P(feasible) = 0`` scores **exactly** zero whatever its objective value.

A raw UCB can be negative, and then the product *rewards* infeasibility: ``-1 * 0.1`` beats
``-1 * 0.9``. **Amendment 5** decides how A2 handles this: `acquisition` shifts the UCB over the
candidate set
so that its minimum is zero, and adds a small epsilon so the minimum-UCB candidate still scores
above zero and an all-equal set still has a winner::

    alpha(x) = [ ucb(x) - min_cand ucb + eps ] * P(feasible | x)
    eps = 1e-6 * (max_cand ucb - min_cand ucb), or 1 if every candidate has the same ucb

The shift is the same for every candidate in a set, so with ``P(feasible) = 1`` the ranking is
exactly UCB's; with ``P(feasible) = 0`` the score is still exactly zero. Note that the score
therefore depends on the candidate set, not on ``x`` alone (Amendment 5, 13 Oct).

Gate (SPEC §10): a unit test asserts that with ``P(feasible) = 0`` the acquisition is exactly
zero. If that test does not exist and pass, the safety argument is not actually wired in.
"""

import numpy as np

BETA: float = 2.33
"""UCB exploration coefficient, as published (decision 10)."""

EPS_REL: float = 1e-6
"""Epsilon of the A2 shift, relative to the UCB range over the candidate set (Amendment 5)."""


def _vector(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def ucb(mean: np.ndarray, std: np.ndarray, beta: float = BETA) -> np.ndarray:
    """Upper confidence bound ``mu + beta * sigma``. Shapes ``(n,)`` in, ``(n,)`` out.

    Deterministic; ``std`` in the units of ``y`` (Amendment 4). Larger is better.
    """
    mean, std = _vector(mean, "mean"), _vector(std, "std")
    if mean.shape != std.shape:
        raise ValueError(f"mean and std differ in shape: {mean.shape} vs {std.shape}")
    if (std < 0).any():
        raise ValueError("std must be non-negative")
    return mean + beta * std


def acquisition(
    mean: np.ndarray,
    std: np.ndarray,
    p_feasible: np.ndarray,
    beta: float = BETA,
) -> np.ndarray:
    """UCB on the scalarised objective, multiplied by ``P(feasible)``. Returns ``(n,)``.

    The UCB is shifted over the candidate set first (see the module docstring, A2), so every
    score is ``>= 0`` and a lower ``P(feasible)`` can never raise it. Exactly zero wherever
    ``p_feasible`` is zero — asserted by unit test, not by inspection.
    """
    u = ucb(mean, std, beta)
    p = _vector(p_feasible, "p_feasible")
    if p.shape != u.shape:
        raise ValueError(f"p_feasible has shape {p.shape}, expected {u.shape}")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p_feasible must lie in [0, 1]")
    if len(u) == 0:
        return u
    shifted = u - u.min()
    spread = shifted.max()
    eps = EPS_REL * spread if spread > 0 else 1.0
    return (shifted + eps) * p


def select(candidates: np.ndarray, scores: np.ndarray) -> int:
    """Index of the best candidate: the argmax of ``scores``, ties to the **lowest index**.

    The tie-break is deterministic so that a resumed run picks what an uninterrupted one would.
    """
    scores = _vector(scores, "scores")
    if len(scores) == 0 or len(scores) != len(np.asarray(candidates)):
        raise ValueError(f"{len(scores)} scores for {len(np.asarray(candidates))} candidates")
    return int(np.argmax(scores))  # numpy returns the first maximum
