"""Hypervolume of the (TIR, CV) front against a fixed reference point (SPEC §8, decision 7).

Convention: **maximisation in every column**, as in BoTorch. The problem maximises ``f1`` (TIR)
and minimises ``f2`` (CV), so objectives enter as ``(f1, -f2)`` via `to_maximisation`, and the
reference point lives in the same space. Only feasible points (``c <= tau``) count.

The algorithm, by hand and fully vectorised (SPEC §8): drop points not strictly better than the
reference, sort by ``f1`` descending, keep the non-dominated ones (each must beat the running
maximum of ``f2`` before it), and sum the strips ``(f1_i - f1_{i+1}) * (f2_i - r2)``. Gate: it
matches BoTorch exactly on a six-point toy set (`test_hypervolume.py`).

The reference point (decision 7)
--------------------------------
Fixed once from the default protocol's objectives, identical for every method, **never
recomputed**. Decision 7 says "x 1.1"; read literally that moves TIR's reference *above* the
default, which would exclude the default itself from the dominated region. `reference_point`
therefore makes it 10% *worse* than the default in each objective: TIR x 0.9, CV x 1.1 — the
rule fixed on 9 Oct (per patient, mean over seeds 0–4 of the default protocol,
`problem.default_reference_point`).
"""

import numpy as np

from gitbo.feasibility import TAU


def to_maximisation(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """``(n, 2)`` array of ``(TIR, -CV)``: both columns maximised."""
    return np.column_stack([np.asarray(f1, dtype=float), -np.asarray(f2, dtype=float)])


def reference_point(f1_default: float, f2_default: float, margin: float = 0.1) -> np.ndarray:
    """Decision 7, in the maximisation space: ``(TIR * (1 - margin), -CV * (1 + margin))``."""
    return np.array([f1_default * (1 - margin), -f2_default * (1 + margin)])


def hypervolume(F: np.ndarray, reference_point: np.ndarray) -> float:
    """Hypervolume dominated by the rows of ``F`` (``(n, 2)``, maximised) above ``reference_point``."""
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    r = np.asarray(reference_point, dtype=float)
    F = F[np.all(F > r, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.lexsort((-F[:, 1], -F[:, 0]))]  # f1 descending, ties by f2 descending
    best_before = np.concatenate([[r[1]], np.maximum.accumulate(F[:, 1])[:-1]])
    F = F[F[:, 1] > best_before]  # non-dominated: f1 falls, so f2 must rise
    widths = F[:, 0] - np.append(F[1:, 0], r[0])
    return float(np.sum(widths * (F[:, 1] - r[1])))


def hypervolume_trace(f1: np.ndarray, f2: np.ndarray, c: np.ndarray,
                      reference_point: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Hypervolume of the feasible points among the first ``k`` evaluations, for ``k = 1..n``.

    Non-decreasing by construction (figure check 1): a dip means a bug, not a result.
    """
    F = to_maximisation(f1, f2)
    feasible = np.asarray(c, dtype=float) <= tau
    return np.array([hypervolume(F[:k][feasible[:k]], reference_point) for k in range(1, len(F) + 1)])
