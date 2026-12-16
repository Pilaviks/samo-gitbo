"""The hard safety filter at delta, and the known-safe fallback.

Addition A3 (SPEC §3.1, §3.2 lines 13–15)
------------------------------------------
Any candidate with ``P(feasible) < delta`` is **refused outright, before evaluation**. If no
candidate passes, the known-safe **fallback protocol** is evaluated instead and ``fallback_used``
is recorded in the results row (contract 2).

The fallback is **not** the plain default: it is the patient's default protocol with every
correction factor at 1.5x, ``x[28:32] = 1`` (Amendment 2, change 4). The plain default failed
once (adult#001 seed 3, TBR 0.044); this one had TBR 0 on all 15 optimisation and all 15
held-out runs (Amendment 3). It is also the anchor every method evaluates first (Amendment 2,
change 8). The hypervolume reference point still comes from the *plain* default (decision 7).

This is a second, harder mechanism on top of the multiplication in `acquisition.py`. The
multiplication makes unsafe candidates unattractive; the filter makes them unreachable.

``delta = 0.5``, set once (Amendment 5, 13 Oct)
------------------------------------------------
Chosen by principle — evaluate only candidates more likely safe than not — not read off a
calibration table. It is **reported** in the paper and **never tuned to make results look
better.** `DELTA` holds it; the functions below still take ``delta`` with no default, so every
caller states it.

What this module has to demonstrate
-----------------------------------
Ablation AB2 (9 Oct) compares the filter on against the filter off. **The filter must reduce
unsafe evaluations — points with ``c > tau`` — relative to filter-off, or it is not wired in**
(SPEC §8, figure check 3). The fallback rate, the share of iterations where nothing passed, is
reported alongside it.

How a candidate is chosen (SPEC §3.2 lines 12–15)
-------------------------------------------------
`choose` takes the acquisition scores already computed over the **whole** candidate set
(line 12, `acquisition.acquisition` — its A2 shift uses the minimum over all candidates), then
refuses every candidate with ``P(feasible) < delta`` (line 13), and returns the argmax of the
survivors, ties to the lowest index (line 15) — or the fallback if none survived (line 14). The
filter never relaxes ``delta`` to find a survivor.

``delta`` is a **required argument with no default**. ``delta=None`` means the filter is off,
which only ablation AB2 may ask for, and it must be passed explicitly.
"""

from dataclasses import dataclass

import numpy as np

E2_DIMENSION: int = 32

DELTA: float = 0.5
"""The hard-filter threshold, set once on 13 Oct (Amendment 5), never tuned: evaluate only
candidates the classifier judges more likely safe than not. Callers pass it explicitly."""


def fallback_protocol(dimension: int = E2_DIMENSION) -> np.ndarray:
    """The known-safe fallback point in ``[0,1]^32``: the default (``0.5``) with CF 1.5x.

    ``x[28:32]`` are the four correction factors (`encoding.py`); 1.0 maps to 1.5x of the
    patient's default, i.e. correction boluses two thirds as large. E2 only.
    """
    if dimension != E2_DIMENSION:
        raise ValueError("the fallback protocol is defined for E2 (D = 32); E1 passes its own")
    x = np.full(E2_DIMENSION, 0.5)
    x[28:32] = 1.0
    return x


def _check_delta(delta: float | None) -> None:
    if delta is not None and not (0.0 < delta <= 1.0):
        raise ValueError(f"delta must be in (0, 1], or None for the filter off; got {delta}")


def passes(p_feasible: np.ndarray, delta: float | None) -> np.ndarray:
    """Boolean mask of candidates the filter lets through: ``p_feasible >= delta``.

    All ``True`` when ``delta is None`` (filter off, AB2).
    """
    _check_delta(delta)
    p = np.asarray(p_feasible, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p_feasible must be a finite 1-D array in [0, 1]")
    return np.ones(len(p), dtype=bool) if delta is None else p >= delta


def filter_candidates(X: np.ndarray, p_feasible: np.ndarray, delta: float | None) -> np.ndarray:
    """Keep only candidates with ``p_feasible >= delta``.

    Returns the surviving rows of ``X``; may be empty, which is the case the caller must handle
    by falling back rather than by relaxing ``delta``.
    """
    X = np.asarray(X)
    mask = passes(p_feasible, delta)
    if len(X) != len(mask):
        raise ValueError(f"{len(X)} candidates but {len(mask)} probabilities")
    return X[mask]


@dataclass(frozen=True)
class Choice:
    """What one iteration evaluates, and the contract 2 fields that record why."""

    x: np.ndarray
    index: int | None          # into the candidate set; None when the fallback is used
    p_feasible: float | None   # P(feasible) of the chosen candidate; None for the fallback
    filtered: int              # candidates refused by the filter (contract 2, a count)
    n_candidates: int
    fallback_used: bool


def choose(X: np.ndarray, scores: np.ndarray, p_feasible: np.ndarray, delta: float | None,
           fallback: np.ndarray) -> Choice:
    """SPEC §3.2 lines 13–15: filter at ``delta``, then argmax, else the fallback.

    ``scores`` are the acquisition values over all of ``X``. ``delta`` has no default on purpose.
    """
    X, scores = np.asarray(X, dtype=float), np.asarray(scores, dtype=float)
    mask = passes(p_feasible, delta)
    if not (len(X) == len(scores) == len(mask)) or scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("X, scores and p_feasible must have one finite entry per candidate")
    n, refused = len(X), int((~mask).sum())
    if not mask.any():
        return Choice(np.asarray(fallback, dtype=float).copy(), None, None, refused, n, True)
    i = int(np.flatnonzero(mask)[np.argmax(scores[mask])])  # first maximum among survivors
    return Choice(X[i].copy(), i, float(np.asarray(p_feasible, dtype=float)[i]), refused, n, False)
