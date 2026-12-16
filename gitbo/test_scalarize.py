import numpy as np
import pytest
import torch

from gitbo.scalarize import RHO, augmented_chebyshev, draw_weights, scalarizer


def obs(n: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.5, 1.0, n), rng.uniform(0.15, 0.4, n)  # TIR, CV


def test_rho_and_weights_on_the_simplex_and_seeded():
    assert RHO == 0.05
    w = draw_weights(2, 7)
    assert w.shape == (2,) and (w >= 0).all() and w.sum() == pytest.approx(1)
    np.testing.assert_array_equal(w, draw_weights(2, 7))
    assert not np.array_equal(w, draw_weights(2, 8))


def test_matches_the_formula_by_hand():
    f1, f2 = obs()
    w = np.array([0.3, 0.7])
    Y = np.column_stack([f1, -f2])
    u = (Y.max(0) - Y) / (Y.max(0) - Y.min(0))
    expected = -((w * u).max(1) + RHO * (w * u).sum(1))
    np.testing.assert_allclose(augmented_chebyshev(f1, f2, w), expected, atol=1e-12)


def test_identical_to_the_qparego_baseline():
    """Same seed -> same weights and same values as `baselines._propose` computes for qParEGO."""
    from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
    from botorch.utils.sampling import sample_simplex

    from gitbo.hypervolume import to_maximisation
    f1, f2 = obs(seed=1)
    s = 12345
    w_baseline = sample_simplex(2, seed=s, dtype=torch.float64).squeeze(0)
    np.testing.assert_array_equal(draw_weights(2, s), w_baseline.numpy())
    Y = torch.tensor(to_maximisation(f1, f2), dtype=torch.float64)
    np.testing.assert_array_equal(augmented_chebyshev(f1, f2, draw_weights(2, s)),
                                  get_chebyshev_scalarization(w_baseline, Y)(Y).numpy())


def test_orientation_more_tir_and_less_cv_is_better():
    f1, f2 = obs(seed=2)
    g = scalarizer(np.array([0.5, 0.5]), f1, f2)
    base = g(np.array([0.7]), np.array([0.3]))
    assert g(np.array([0.8]), np.array([0.3])) > base  # higher TIR
    assert g(np.array([0.7]), np.array([0.2])) > base  # lower CV
    # the observed ideal point (best TIR, best CV) scores 0, the maximum
    assert g(np.array([f1.max()]), np.array([f2.min()]))[0] == pytest.approx(0.0, abs=1e-12)
    assert (augmented_chebyshev(f1, f2, np.array([0.5, 0.5])) <= 1e-12).all()


def test_a_one_sided_weight_ranks_by_that_objective():
    f1, f2 = obs(seed=3)
    g = augmented_chebyshev(f1, f2, np.array([1.0, 0.0]))
    np.testing.assert_array_equal(np.argsort(g, kind="stable"), np.argsort(f1, kind="stable"))
    g = augmented_chebyshev(f1, f2, np.array([0.0, 1.0]))
    np.testing.assert_array_equal(np.argsort(g, kind="stable"), np.argsort(-f2, kind="stable"))


def test_rejects_bad_input():
    f1, f2 = obs()
    with pytest.raises(ValueError):
        augmented_chebyshev(f1, f2, np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        augmented_chebyshev(np.full(5, 0.8), np.linspace(0.2, 0.3, 5), np.array([0.5, 0.5]))
