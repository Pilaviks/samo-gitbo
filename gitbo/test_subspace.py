import numpy as np
import pytest
from scipy.linalg import subspace_angles

from gitbo.subspace import (build_subspace, centroid, choose_r, fisher_matrix, generate_candidates,
                            subspace_alignment, top_eigenvectors)

D = 32


def directions(k: int, seed: int = 0) -> np.ndarray:
    """``k`` orthonormal directions in R^D, as columns."""
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, k)))
    return Q


def obs(n: int = 40, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).random((n, D))


def test_recovers_two_known_directions():
    """f(x) = sin(3 a.x) + (b.x)^2 depends on span{a, b} only; exact analytic gradients."""
    A = directions(2)
    a, b = A[:, 0], A[:, 1]
    X = obs()
    G = np.cos(3 * X @ a)[:, None] * 3 * a + 2 * (X @ b)[:, None] * b
    V, log = build_subspace([G], r=2)
    assert V.shape == (D, 2) and log["subspace_dim"] == 2
    assert np.degrees(subspace_angles(V, A)).max() < 1e-3  # ~sqrt(eps) is the floor
    np.testing.assert_allclose(V.T @ V, np.eye(2), atol=1e-12)


def test_stacked_rescaling_keeps_a_small_scale_objective():
    """Objective 1 is huge and spreads over 3 directions; objective 2 is tiny, along b.

    With Frobenius rescaling, b carries half the energy of H and must be in the top 2; a plain
    stack of raw gradients would hand both directions to objective 1.
    """
    Q = directions(4, seed=3)
    A, b = Q[:, :3], Q[:, 3]
    X = obs(60)
    G1 = 1e3 * 2 * (X @ A) @ A.T  # grad of 1e3 * sum_j (a_j . x)^2
    G2 = 1e-3 * np.ones((len(X), 1)) * b  # grad of 1e-3 * b.x
    V, log = build_subspace([G1, G2], r=2, mode="stacked")
    assert np.linalg.norm(V.T @ b) > 1 - 1e-9  # objective 2 is in
    assert np.degrees(subspace_angles(V, A)).min() < 1e-3  # objective 1 is in too (angle floor ~sqrt(eps))
    assert log["top_eigenvalues"][0] == pytest.approx(0.5)
    raw, _ = top_eigenvectors(np.vstack([G1, G2]).T @ np.vstack([G1, G2]), 2)
    assert np.linalg.norm(raw.T @ b) < 1e-6  # what the rescaling prevents


def test_per_objective_returns_one_basis_each():
    Q = directions(2, seed=4)
    X = obs()
    G1, G2 = np.outer(X @ Q[:, 0], Q[:, 0]), np.outer(np.ones(len(X)), Q[:, 1])
    V, log = build_subspace([G1, G2], r=1, mode="per_objective")
    assert len(V) == 2 and log["subspace_dim"] == [1, 1]
    assert abs(V[0][:, 0] @ Q[:, 0]) == pytest.approx(1) and abs(V[1][:, 0] @ Q[:, 1]) == pytest.approx(1)


def test_fisher_matrix_has_trace_one_and_is_psd():
    G = np.random.default_rng(5).normal(size=(20, D)) * 7
    H = fisher_matrix([G, G * 1e-4])
    assert np.trace(H) == pytest.approx(1.0) and np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() > -1e-12


def test_eigenvector_signs_are_fixed():
    H = fisher_matrix(np.random.default_rng(6).normal(size=(20, D)))
    V1, _ = top_eigenvectors(H, 5)
    V2, _ = top_eigenvectors(H.copy(), 5)
    np.testing.assert_array_equal(V1, V2)
    assert (V1[np.abs(V1).argmax(axis=0), range(5)] > 0).all()


def test_variance_fraction_picks_r_from_a_known_spectrum():
    assert choose_r([4, 3, 2, 1], 0.7) == 2
    assert choose_r([4, 3, 2, 1], 0.71) == 3
    assert choose_r([4, 3, 2, 1], 1.0) == 4
    lam = np.array([4.0, 3.0, 2.0, 1.0] + [0.0] * (D - 4))
    G = np.diag(np.sqrt(lam))  # G^T G = diag(lam)
    V, log = build_subspace([G], variance_fraction=0.7)
    assert log["subspace_dim"] == 2
    np.testing.assert_allclose(log["top_eigenvalues"], [0.4, 0.3])
    np.testing.assert_allclose(np.abs(V), np.eye(D)[:, :2], atol=1e-12)


def test_alignment_is_one_inside_and_zero_orthogonal():
    Q = directions(3, seed=7)
    V = Q[:, :2]
    X = obs()
    inside = np.outer(X @ Q[:, 0], Q[:, 0])
    outside = np.outer(np.ones(len(X)), Q[:, 2])
    assert subspace_alignment(V, inside) == pytest.approx(1.0)
    assert subspace_alignment(V, outside) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(subspace_alignment(V, np.zeros((5, D))))
    _, log = build_subspace([inside], r=2, constraint_gradients=outside)
    assert 0.0 <= log["subspace_alignment"] <= 1.0


def test_candidates_shape_bounds_no_clipping_from_the_centre_and_seeded():
    V = directions(10, seed=8)
    x_ref = np.full(D, 0.5)
    log = {}
    X = generate_candidates(V, x_ref, m=5_000, s=0.2, rng=np.random.default_rng(0), log=log)
    assert X.shape == (5_000, D) and X.min() >= 0 and X.max() <= 1
    assert log["clipped_fraction"] == 0.0
    # guaranteed, not lucky: no coordinate can move more than s * sqrt(r) * (largest row norm)
    assert 0.2 * np.sqrt(10) * np.linalg.norm(V, axis=1).max() < 0.5
    np.testing.assert_array_equal(X, generate_candidates(V, x_ref, m=5_000, rng=np.random.default_rng(0)))
    assert not np.array_equal(X, generate_candidates(V, x_ref, m=5_000, rng=np.random.default_rng(1)))
    wide = {}
    generate_candidates(V, x_ref, m=5_000, s=1.0, rng=np.random.default_rng(0), log=wide)
    assert wide["clipped_fraction"] > 0.5  # the paper's [-1, 1] at D = 32 (Amendment 4)
    with pytest.raises(ValueError):
        generate_candidates(V, x_ref, m=10)  # no unseeded draws


def test_centroid():
    X = obs()
    np.testing.assert_array_equal(centroid(X), X.mean(axis=0))


def test_method_smoke_iteration_runs():
    """Integration: TabPFN surrogates -> gradients -> stacked subspace -> candidates -> UCB."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments" / "method_smoke.py"
    spec = importlib.util.spec_from_file_location("method_smoke", path)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    _, out = smoke.run(m=500)
    assert out["subspace_dim"] == 10 and out["clipped_fraction"] == 0.0
    assert 0.0 <= out["subspace_alignment"] <= 1.0
    assert out["x_next"].shape == (D,) and ((out["x_next"] >= 0) & (out["x_next"] <= 1)).all()
