"""The gradient-informed subspace: gradients -> H -> eigendecomposition -> top-r basis.

As published in GIT-BO (SPEC §2)
--------------------------------
Fisher information matrix ``H = E[ grad mu(x) grad mu(x)^T ]``; the top-``r`` eigenvectors form
the gradient-informed subspace ``V_r``. **Fixed ``r = 10``** in all published experiments, and
fixed ``r = 10`` here as the faithful default (decision 9). The adaptive rule is a **logged
variant** (V3), not the default — Amendment 1, change 5. Gradients are those of the TabPFN
predictive mean, taken **at the observations** (paper App. B.9; Amendment 4), in normalised
coordinates (`TabPFNSurrogate.mean_gradient`).

Deviation D1 — several objectives (SPEC §3.1, decision 6)
----------------------------------------------------------
GIT-BO has one objective, so ``H`` is unambiguous. With two, ``H`` can be built from gradients
**stacked** across both objectives, or as **one subspace per objective**. Stacked is the
default; per-objective is the logged variant.

This comparison (V1) is **novelty claim N2** — a reported finding, not an implementation
detail, and not a config note. Amendment 1, change 2.

**Rescaling before stacking.** Gradients come in each objective's units, and TIR and CV differ in
scale, so a plain stack would let the larger-unit objective own the subspace. Each objective's
gradient matrix is divided by its Frobenius norm before stacking, ``G_k / ||G_k||_F``, so every
objective contributes exactly the same total gradient energy, ``trace(G_k^T G_k) = 1``, to ``H``.
Then ``H = (1/K) sum_k G_k^T G_k`` over the ``K`` objectives, which is ``G^T G`` of the stack up to a
constant, and has trace 1: each eigenvalue is the *fraction* of gradient energy along its
direction. The alternative, gradients in standardised-``y`` units, equalises the objectives'
output spread instead: an objective that varies a lot but barely depends on ``x`` near the data
would still get a small share. Frobenius scaling equalises what ``H`` is actually made of.
An objective whose gradients are all zero contributes nothing, and is logged.

Per-objective mode builds the same normalised ``H_k`` for each objective and returns one basis
each. How V1 combines their candidates is decided later; this module only makes them available.

Candidates (SPEC §3.2 line 11; Amendment 4)
-------------------------------------------
``z ~ U([-s, s]^r)`` with **``s = 0.2``**, ``X = clip(x_ref + V_r z, 0, 1)``, ``x_ref`` the centroid of
the observations, **``m = 5,000``** per iteration. ``s = 0.2`` is the upstream code's scale and a
documented deviation from the paper's ``[-1, 1]``, which clips almost every candidate at D = 32.

Contract 5 — subspace logging (SPEC §5)
---------------------------------------
Every iteration, this module logs:

- ``subspace_dim`` — the selected subspace dimension
- ``top_eigenvalues`` — the leading ``subspace_dim`` eigenvalues of ``H`` (trace-normalised, above)
- ``subspace_alignment`` — how much of the **constraint**'s dominant gradient direction lies in
  the **objective** subspace: ``||V_r^T u_c||``, with ``u_c`` the top eigenvector of the
  constraint's ``H_c``. It is the cosine of the angle between ``u_c`` and the subspace, in
  ``[0, 1]``: 1 means candidates can move along the direction that most changes ``c``; 0 means
  the objective subspace is blind to it — the V2 question exactly
- ``clipped_fraction`` — the share of candidates with at least one coordinate clipped to the box

The alignment log costs minutes to add and **cannot be recovered in week 4** without relaunching
runs, which the plan forbids. It is instrumented from the first run (Amendment 1, change 3) and
feeds the V2 go/no-go on 8 Oct: if the two subspaces nearly coincide, V2 is dropped in one
sentence; if they diverge, it is reported (novelty claim N5).

A subspace that never stabilises is a finding to report, not a bug to hide (SPEC §8).
"""

from typing import Literal

import numpy as np

R_DEFAULT: int = 10
"""Subspace dimension, fixed, faithful to GIT-BO (decision 9)."""

N_CANDIDATES: int = 5_000
"""Candidates per iteration (Amendment 4)."""

SCALE: float = 0.2
"""Half-width ``s`` of the candidate box ``U([-s, s]^r)`` (Amendment 4)."""


def _normalised(G: np.ndarray) -> tuple[np.ndarray, bool]:
    """``G / ||G||_F`` and whether ``G`` had any gradient at all."""
    G = np.asarray(G, dtype=float)
    if G.ndim != 2 or not np.isfinite(G).all():
        raise ValueError(f"gradients must be a finite (n_obs, D) matrix, got shape {G.shape}")
    norm = np.linalg.norm(G)
    return (G / norm, True) if norm > 0 else (G, False)


def fisher_matrix(gradients: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """``H = (1/K) sum_k G_k^T G_k`` over Frobenius-normalised gradient matrices. Returns ``(D, D)``.

    One matrix, or a list of one ``(n_obs, D)`` matrix per objective (stacked, decision 6).
    Asserted symmetric and PSD, per SPEC §3.2 line 8.
    """
    G_list = [gradients] if isinstance(gradients, np.ndarray) else list(gradients)
    D = np.asarray(G_list[0]).shape[1]
    H = np.zeros((D, D))
    for G in G_list:
        Gn, _ = _normalised(G)
        if Gn.shape[1] != D:
            raise ValueError("every gradient matrix must have the same D")
        H += Gn.T @ Gn
    H = (H + H.T) / (2 * len(G_list))
    assert np.allclose(H, H.T), "H is not symmetric"
    lo = np.linalg.eigvalsh(H).min()
    assert lo >= -1e-10 * max(1.0, np.trace(H)), f"H is not PSD (min eigenvalue {lo})"
    return H


def top_eigenvectors(H: np.ndarray, r: int = R_DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Top-``r`` eigenvectors of ``H``, largest first. Returns ``(V_r, eigenvalues)``.

    ``V_r`` is ``(D, r)`` and orthonormal; ``eigenvalues`` are all ``D``, descending, clipped at 0.
    Each eigenvector's sign is fixed (largest-magnitude entry positive), so the basis is the
    same on every machine and every resume.
    """
    w, V = np.linalg.eigh(H)
    w, V = np.clip(w[::-1], 0.0, None), V[:, ::-1]
    idx = np.abs(V).argmax(axis=0)
    V = V * np.sign(V[idx, np.arange(V.shape[1])])
    return V[:, :r], w


def choose_r(eigenvalues: np.ndarray, variance_fraction: float) -> int:
    """V3: the smallest ``r`` whose leading eigenvalues cover ``variance_fraction`` of the total."""
    if not 0 < variance_fraction <= 1:
        raise ValueError("variance_fraction must be in (0, 1]")
    w = np.clip(np.asarray(eigenvalues, dtype=float), 0.0, None)
    total = w.sum()
    if total == 0:
        return len(w)
    return int(np.searchsorted(np.cumsum(w) / total, variance_fraction - 1e-12) + 1)


def subspace_alignment(V_objective: np.ndarray, constraint_gradients: np.ndarray) -> float:
    """``||V^T u_c||`` in ``[0, 1]``: the cosine between the constraint's top gradient direction
    ``u_c`` and the objective subspace ``V`` (contract 5). NaN if the constraint has no gradient.
    """
    _, nonzero = _normalised(constraint_gradients)
    if not nonzero:
        return float("nan")
    u, _ = top_eigenvectors(fisher_matrix(constraint_gradients), 1)
    return float(np.clip(np.linalg.norm(V_objective.T @ u[:, 0]), 0.0, 1.0))


def build_subspace(
    G_list: list[np.ndarray],
    r: int = R_DEFAULT,
    mode: Literal["stacked", "per_objective"] = "stacked",
    variance_fraction: float | None = None,
    constraint_gradients: np.ndarray | None = None,
) -> tuple[np.ndarray | list[np.ndarray], dict]:
    """The gradient-informed subspace from one ``(n_obs, D)`` gradient matrix per objective.

    ``stacked`` (D1 default) returns ``V_r`` ``(D, r)``; ``per_objective`` returns a list with one
    ``(D, r_k)`` basis per objective. ``variance_fraction`` (V3, off by default) replaces the fixed
    ``r`` by `choose_r`. With ``constraint_gradients`` (from the ``c`` surrogate, at the same
    observations) the alignment is logged. The log dict holds the contract 5 fields; in
    per-objective mode each is a list, one entry per objective.
    """
    if mode not in ("stacked", "per_objective"):
        raise ValueError(f"unknown mode {mode!r}")
    G_list = [np.asarray(G, dtype=float) for G in G_list]
    zero = [k for k, G in enumerate(G_list) if not _normalised(G)[1]]

    def one(gradients):
        H = fisher_matrix(gradients)
        _, w = top_eigenvectors(H, H.shape[0])
        k = choose_r(w, variance_fraction) if variance_fraction is not None else r
        k = min(k, H.shape[0])
        V, _ = top_eigenvectors(H, k)
        align = (subspace_alignment(V, constraint_gradients)
                 if constraint_gradients is not None else None)
        return V, k, w[:k], align

    if mode == "stacked":
        V, k, w, align = one(G_list)
        log = dict(subspace_dim=k, top_eigenvalues=w, subspace_alignment=align)
    else:
        parts = [one([G]) for G in G_list]
        V = [p[0] for p in parts]
        log = dict(subspace_dim=[p[1] for p in parts], top_eigenvalues=[p[2] for p in parts],
                   subspace_alignment=[p[3] for p in parts])
    log["zero_gradient_objectives"] = zero
    return V, log


def centroid(X_obs: np.ndarray) -> np.ndarray:
    """``x_ref``: the centroid of the observed points (SPEC §2)."""
    return np.asarray(X_obs, dtype=float).mean(axis=0)


def generate_candidates(
    V_r: np.ndarray,
    x_ref: np.ndarray,
    m: int = N_CANDIDATES,
    s: float = SCALE,
    rng: np.random.Generator | None = None,
    log: dict | None = None,
) -> np.ndarray:
    """``m`` candidates ``clip(x_ref + V_r z, 0, 1)``, ``z ~ U([-s, s]^r)``. Returns ``(m, D)``.

    ``rng`` is required and must be seeded by the caller: nothing here draws from global state.
    If ``log`` is given, ``log["clipped_fraction"]`` is set to the share of candidates with at
    least one coordinate clipped (contract 5).
    """
    if rng is None:
        raise ValueError("pass a seeded np.random.Generator")
    V_r, x_ref = np.asarray(V_r, dtype=float), np.asarray(x_ref, dtype=float)
    Z = rng.uniform(-s, s, size=(m, V_r.shape[1]))
    raw = x_ref + Z @ V_r.T
    X = np.clip(raw, 0.0, 1.0)
    if log is not None:
        log["clipped_fraction"] = float(np.mean((X != raw).any(axis=1))) if m else 0.0
    return X
