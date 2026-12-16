import numpy as np
import pytest

from gitbo.baselines import AcqOptions, nondominated_feasible, qnehvi, qparego, sobol
from gitbo.fake import fake_evaluate
from gitbo.hypervolume import reference_point
from gitbo.problem import Problem, initial_design
from gitbo.results import decode, read_results

FAST = AcqOptions(num_restarts=2, raw_samples=64, mc_samples=32, maxiter=30)


def fake_problem(seed: int = 0) -> Problem:
    f1, f2, _ = fake_evaluate(np.full(32, 0.5), "fake", seed)
    return Problem(name="fake", seed=seed, dimension=32,
                   evaluate=lambda X: np.array([fake_evaluate(x, "fake", seed) for x in np.atleast_2d(X)]),
                   reference_point=reference_point(f1, f2), scenario_id="test-fake")


def test_initial_design_is_seeded_lhs():
    a, b = initial_design(10, 32, 0), initial_design(10, 32, 0)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, initial_design(10, 32, 1))
    # Latin hypercube: each coordinate has exactly one point in each of the 10 strata
    assert all(sorted(np.floor(a[:, j] * 10).astype(int)) == list(range(10)) for j in range(32))


def test_sobol_rows_and_resume(tmp_path):
    p = fake_problem()
    path = tmp_path / "sobol.parquet"
    sobol(p, budget=5, n_initial=7, results_path=path, chunk=4)
    df = read_results(path)
    assert len(df) == 12 and list(df.iteration) == list(range(12))
    assert (df.method == "sobol").all() and (df.scenario_id == "test-fake").all()
    assert df.weight_vector.isna().all() and df.p_feasible.isna().all()
    # a longer budget resumes after the existing rows instead of starting over
    sobol(p, budget=9, n_initial=7, results_path=path, chunk=4)
    df2 = read_results(path)
    assert len(df2) == 16
    np.testing.assert_array_equal(np.stack(decode(df2.x[:12])), np.stack(decode(df.x)))


@pytest.mark.parametrize("method", [qnehvi, qparego])
def test_bo_rows_follow_the_contract(method, tmp_path):
    p = fake_problem()
    path = tmp_path / "run.parquet"
    front = method(p, budget=3, n_initial=6, results_path=path, opts=FAST)
    df = read_results(path)
    assert len(df) == 9 and list(df.iteration) == list(range(9))
    np.testing.assert_array_equal(np.stack(decode(df.x[:6])), initial_design(6, 32, 0))  # shared design
    X = np.stack(decode(df.x))
    assert np.all((X >= 0) & (X <= 1))
    Y = df[["f1", "f2", "c"]].to_numpy()
    np.testing.assert_allclose(Y, p.evaluate(X))
    assert len(front) >= 1
    w = decode(df.weight_vector)
    if method is qparego:
        assert all(v is None for v in w[:6])
        assert all(v.shape == (2,) and np.isclose(v.sum(), 1) and np.all(v >= 0) for v in w[6:])
    else:
        assert all(v is None for v in w)


@pytest.mark.parametrize("method", [qnehvi, qparego])
def test_resume_equals_uninterrupted(method, tmp_path):
    p = fake_problem()
    full, part = tmp_path / "full.parquet", tmp_path / "part.parquet"
    method(p, budget=4, n_initial=6, results_path=full, opts=FAST)
    method(p, budget=2, n_initial=6, results_path=part, opts=FAST)  # "dies" after 2 iterations
    method(p, budget=4, n_initial=6, results_path=part, opts=FAST)  # restarted
    a, b = read_results(full), read_results(part)
    np.testing.assert_array_equal(np.stack(decode(a.x)), np.stack(decode(b.x)))
    assert len(b) == 10


def test_refuses_another_runs_file(tmp_path):
    path = tmp_path / "run.parquet"
    sobol(fake_problem(0), budget=1, n_initial=2, results_path=path)
    with pytest.raises(RuntimeError):
        sobol(fake_problem(1), budget=1, n_initial=2, results_path=path)


def test_nondominated_feasible():
    X = np.arange(5)[:, None]
    Y = np.array([[0.9, 0.2, 0.0],   # front
                  [0.8, 0.1, 0.0],   # front
                  [0.7, 0.3, 0.0],   # dominated
                  [0.99, 0.05, 0.5],  # infeasible
                  [0.9, 0.2, 0.04]])  # duplicate of 0, feasible at the boundary: neither dominates
    assert sorted(nondominated_feasible(X, Y).ravel()) == [0, 1, 4]


def test_anchor_comes_first_for_every_method(tmp_path):
    from dataclasses import replace
    anchor = np.full(32, 0.5)
    anchor[28:32] = 1.0
    p = replace(fake_problem(), anchor=anchor)
    for name, fn, kw in (("s", sobol, {}), ("n", qnehvi, dict(opts=FAST)), ("p", qparego, dict(opts=FAST))):
        path = tmp_path / f"{name}.parquet"
        fn(p, budget=1, n_initial=5, results_path=path, **kw)
        X = np.stack(decode(read_results(path).x))
        np.testing.assert_array_equal(X[0], anchor)
        assert len(X) == 6


def test_resume_with_another_n_initial_is_refused(tmp_path):
    path = tmp_path / "run.parquet"
    qnehvi(fake_problem(), budget=1, n_initial=6, results_path=path, opts=FAST)
    for n0 in (8, 3):
        with pytest.raises(RuntimeError, match="initial design"):
            qnehvi(fake_problem(), budget=1, n_initial=n0, results_path=path, opts=FAST)


def test_resume_under_another_scenario_is_refused(tmp_path):
    from dataclasses import replace
    path = tmp_path / "run.parquet"
    sobol(fake_problem(), budget=1, n_initial=2, results_path=path)
    with pytest.raises(RuntimeError, match="scenario"):
        sobol(replace(fake_problem(), scenario_id="test-other"), budget=2, n_initial=2, results_path=path)


def test_failing_iteration_does_not_crash_loop(tmp_path, monkeypatch):
    from gitbo import baselines

    def broken(X, Y):
        raise RuntimeError("GP fit failed")

    monkeypatch.setattr(baselines, "_fit", broken)
    path = tmp_path / "run.parquet"
    with pytest.warns(UserWarning, match="random point"):
        qnehvi(fake_problem(), budget=2, n_initial=4, results_path=path, opts=FAST)
    assert len(read_results(path)) == 6  # the run moved on


def test_problem_tau_is_used():
    X = np.arange(2)[:, None]
    Y = np.array([[0.9, 0.2, 0.05], [0.8, 0.3, 0.0]])
    assert nondominated_feasible(X, Y, tau=0.1).ravel().tolist() == [0]
    assert nondominated_feasible(X, Y).ravel().tolist() == [1]
