import numpy as np
import pytest
import torch
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning

from gitbo.hypervolume import hypervolume, hypervolume_trace, reference_point, to_maximisation


def botorch_hv(F, r) -> float:
    Y = torch.tensor(np.asarray(F), dtype=torch.float64)
    return float(DominatedPartitioning(ref_point=torch.tensor(r, dtype=torch.float64), Y=Y)
                 .compute_hypervolume())


def test_matches_botorch_exactly_on_six_points():
    F = np.array([[0.875, -0.375], [0.75, -0.25], [0.625, -0.125],
                  [0.5, -0.5], [0.25, -0.0625], [0.8125, -0.4375]])  # the last two are dominated
    r = np.array([0.125, -0.625])
    assert hypervolume(F, r) == botorch_hv(F, r)


@pytest.mark.parametrize("seed", range(10))
def test_matches_botorch_on_random_sets(seed):
    rng = np.random.default_rng(seed)
    F = rng.random((int(rng.integers(1, 60)), 2))
    r = rng.random(2) * 0.3
    assert hypervolume(F, r) == pytest.approx(botorch_hv(F, r), rel=1e-12, abs=1e-15)


def test_edge_cases():
    r = np.zeros(2)
    assert hypervolume(np.empty((0, 2)), r) == 0.0
    assert hypervolume([[-1.0, 5.0], [5.0, 0.0]], r) == 0.0  # nothing strictly beyond the reference
    assert hypervolume([[1.0, 1.0], [1.0, 1.0], [0.5, 0.5]], r) == 1.0  # duplicates, dominated


def test_reference_point_is_worse_than_the_default():
    r = reference_point(0.72, 0.26)
    d = to_maximisation([0.72], [0.26])[0]
    assert np.all(d > r)
    np.testing.assert_allclose(r, [0.72 * 0.9, -0.26 * 1.1])


def test_trace_is_monotone_and_ignores_infeasible():
    rng = np.random.default_rng(0)
    f1, f2, c = rng.uniform(0.5, 0.95, 50), rng.uniform(0.15, 0.4, 50), rng.uniform(0, 0.1, 50)
    r = reference_point(0.6, 0.35)
    tr = hypervolume_trace(f1, f2, c, r)
    assert np.all(np.diff(tr) >= 0)
    feas = c <= 0.04
    assert tr[-1] == hypervolume(to_maximisation(f1[feas], f2[feas]), r)
    c_bad = c.copy()
    c_bad[np.argmax(f1)] = 0.5  # the best-TIR point becomes infeasible
    assert hypervolume_trace(f1, f2, c_bad, r)[-1] <= tr[-1]
