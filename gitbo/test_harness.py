import numpy as np
import pytest
import torch
from botorch.test_functions.multi_objective import C2DTLZ2
from scipy.stats import qmc

from gitbo import harness, run
from gitbo.feasibility import TAU
from gitbo.hypervolume import hypervolume, to_maximisation
from gitbo.results import decode, read_results


@pytest.mark.parametrize("D", [30, 100])
def test_the_anchor_is_feasible_dominated_and_inside_the_reference_point(D):
    x = harness.anchor_point(D)
    assert x.min() >= 0 and x.max() <= 1
    f1, f2, c = harness.c2dtlz2_evaluate(x, D)[0]
    np.testing.assert_allclose([-f1, f2], [0.85, 0.85], atol=1e-12)
    assert TAU - c >= 0.02  # slack clearly positive
    front = np.full(D, 0.5)  # x0 = 0.5, g = 0: the front point (0.707, 0.707), feasible
    g1, g2, gc = harness.c2dtlz2_evaluate(front, D)[0]
    assert gc <= TAU and g1 > f1 and g2 < f2  # strictly dominates the anchor
    assert np.all(to_maximisation([f1], [f2])[0] > harness.REFERENCE_POINT)
    assert hypervolume(to_maximisation([f1], [f2]), harness.REFERENCE_POINT) > 0
    np.testing.assert_array_equal(harness.synthetic_problem(D, 3).anchor, x)


@pytest.mark.parametrize("D", [30, 100])
def test_the_sign_mapping_matches_botorch(D):
    """f1 = -obj0, f2 = obj1, and c <= 0.04 exactly when BoTorch calls the point feasible."""
    rng = np.random.default_rng(0)
    near = np.full((256, D), 0.5) + rng.normal(0, 0.04, (256, D))  # near the front: both classes
    near[:, 0] = rng.random(256)
    X = np.vstack([qmc.Sobol(d=D, scramble=True, seed=0).random(256), near.clip(0, 1)])
    Y = harness.c2dtlz2_evaluate(X, D)
    prob = C2DTLZ2(dim=D, num_objectives=2)
    Xt = torch.tensor(X, dtype=torch.float64)
    obj, feasible = prob.evaluate_true(Xt).numpy(), prob.is_feasible(Xt).numpy()
    np.testing.assert_allclose(Y[:, 0], -obj[:, 0])
    np.testing.assert_allclose(Y[:, 1], obj[:, 1])
    assert 0 < feasible.sum() < len(X)
    np.testing.assert_array_equal(Y[:, 2] <= TAU, feasible)


def test_e1_problem_carries_its_own_provenance():
    p = harness.synthetic_problem(30, 0)
    assert (p.name, p.scenario_id, p.sim_version, p.dimension) == ("c2dtlz2", "c2dtlz2-v1", harness.SIM_VERSION, 30)
    assert harness.SIM_VERSION.startswith("botorch-")
    with pytest.raises(ValueError):
        harness.synthetic_problem(30, 0, "mw7")


@pytest.mark.parametrize("method", ["samo-gitbo", "sobol"])
def test_a_tiny_e1_run_writes_a_valid_run_file(method, tmp_path):
    argv = ["--method", method, "--dimension", "30", "--seed", "0", "--budget", "3",
            "--n-initial", "5", "--anchor", "fallback", "--results-dir", str(tmp_path)]
    assert run.main(argv) == 0
    path = tmp_path / f"{method}__c2dtlz2__seed0__D30.parquet"
    assert run.cell_file(run.build_parser().parse_args(argv)) == path
    df = read_results(path)
    assert list(df.iteration) == list(range(8))
    assert (df.patient == "c2dtlz2").all() and (df.dimension == 30).all()
    assert (df.scenario_id == "c2dtlz2-v1").all() and (df.sim_version == harness.SIM_VERSION).all()
    X = np.stack(decode(df.x))
    np.testing.assert_allclose(X[0], harness.anchor_point(30))
    np.testing.assert_array_equal(df.feasible, df.c <= TAU)
    np.testing.assert_allclose(df[["f1", "f2", "c"]].to_numpy(),
                               harness.c2dtlz2_evaluate(X, 30))
    if method == "samo-gitbo":
        bo = df[df.iteration >= 5]
        assert (bo.n_candidates == 5_000).all() and bo.fallback_used.notna().all()
    assert run.main(argv) == 0 and len(read_results(path)) == 8  # resume of a finished cell: no-op


def test_e1_refuses_to_run_without_its_anchor(tmp_path, capsys):
    argv = ["--method", "sobol", "--dimension", "30", "--seed", "0", "--budget", "1",
            "--n-initial", "3", "--results-dir", str(tmp_path)]
    assert run.main(argv) == 1
    assert "--anchor fallback" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.parquet"))


def test_the_shift_is_fixed_by_its_seed_and_shared_across_dimensions():
    c30, c100 = harness.shift(30), harness.shift(100)
    assert c30.shape == (29,) and c100.shape == (99,)
    np.testing.assert_array_equal(c30, c100[:29])  # the first D - 1 draws of one stream
    np.testing.assert_array_equal(c100, np.random.default_rng(447).uniform(0.25, 0.75, 99))
    assert c100.min() >= 0.25 and c100.max() <= 0.75


@pytest.mark.parametrize("D", [30, 100])
def test_the_shifted_problem_with_c_at_one_half_is_botorch_c2dtlz2(D, monkeypatch):
    X = np.random.default_rng(1).random((300, D))
    monkeypatch.setattr(harness, "shift", lambda d: np.full(d - 1, 0.5))
    np.testing.assert_allclose(harness.c2dtlz2_evaluate(X, D, "c2dtlz2s"), harness.c2dtlz2_evaluate(X, D),
                               rtol=1e-13, atol=1e-13)  # NumPy vs BoTorch: equal to rounding


@pytest.mark.parametrize("D", [30, 100])
def test_the_shifted_problem_uses_g_around_c(D):
    X = np.random.default_rng(2).random((300, D))
    g = ((X[:, 1:] - harness.shift(D)) ** 2).sum(axis=1)
    f1, f2, _ = harness.c2dtlz2_evaluate(X, D, "c2dtlz2s").T
    np.testing.assert_allclose(-f1, (1 + g) * np.cos(X[:, 0] * np.pi / 2), rtol=1e-12)
    np.testing.assert_allclose(f2, (1 + g) * np.sin(X[:, 0] * np.pi / 2), rtol=1e-12)


@pytest.mark.parametrize("D", [30, 100])
def test_the_shifted_anchor_is_feasible_dominated_and_inside_the_reference_point(D):
    x = harness.anchor_point(D, "c2dtlz2s")
    assert x.min() >= 0 and x.max() <= 1
    f1, f2, c = harness.c2dtlz2_evaluate(x, D, "c2dtlz2s")[0]
    np.testing.assert_allclose([-f1, f2], [0.85, 0.85], atol=1e-12)
    assert TAU - c >= 0.02
    front = np.concatenate([[0.5], harness.shift(D)])
    g1, g2, gc = harness.c2dtlz2_evaluate(front, D, "c2dtlz2s")[0]
    assert gc <= TAU and g1 > f1 and g2 < f2
    assert np.all(to_maximisation([f1], [f2])[0] > harness.REFERENCE_POINT)
    p = harness.synthetic_problem(D, 0, "c2dtlz2s")
    assert (p.name, p.scenario_id) == ("c2dtlz2s", "c2dtlz2-shifted-v1")
    np.testing.assert_array_equal(p.anchor, x)


def test_a_tiny_shifted_e1_run_writes_its_own_run_file(tmp_path):
    argv = ["--method", "samo-gitbo-s1", "--problem", "c2dtlz2s", "--dimension", "30", "--seed", "0",
            "--budget", "2", "--n-initial", "5", "--anchor", "fallback", "--results-dir", str(tmp_path)]
    assert run.main(argv) == 0
    df = read_results(tmp_path / "samo-gitbo-s1__c2dtlz2s__seed0__D30.parquet")
    assert list(df.iteration) == list(range(7)) and (df.method == "samo-gitbo-s1").all()
    assert (df.scenario_id == "c2dtlz2-shifted-v1").all()
    X = np.stack(decode(df.x))
    np.testing.assert_allclose(X[0], harness.anchor_point(30, "c2dtlz2s"))
    np.testing.assert_allclose(df[["f1", "f2", "c"]].to_numpy(), harness.c2dtlz2_evaluate(X, 30, "c2dtlz2s"))
