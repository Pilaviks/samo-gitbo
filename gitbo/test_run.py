import numpy as np
import pytest

from gitbo import problem, run
from gitbo.results import read_results, run_lock
from gitbo.test_baselines import fake_problem


def test_parser_defaults():
    a = run.build_parser().parse_args(["--method", "qnehvi", "--patient", "adult#001", "--seed", "2"])
    assert (a.dimension, a.budget, a.threads, a.n_jobs, a.anchor) == (32, 100, 1, 1, "none")
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["--method", "turbo", "--seed", "0"])  # cut in decision 14


@pytest.mark.parametrize("method", run.GITBO_METHODS)
def test_gitbo_methods_run_end_to_end(method, tmp_path, monkeypatch):
    """Every GIT-BO method runs through run.py into its own run file, contract 5 logged."""
    monkeypatch.setattr(problem, "simglucose_problem", lambda *a, **k: fake_problem(0))
    argv = ["--method", method, "--patient", "adult#001", "--seed", "0", "--budget", "2",
            "--n-initial", "8", "--anchor", "fallback", "--results-dir", str(tmp_path)]
    assert run.main(argv) == 0
    df = read_results(run.cell_file(run.build_parser().parse_args(argv)))
    assert list(df.iteration) == list(range(10))
    bo = df[df.iteration >= 8]
    assert bo.weight_vector.notna().all() and bo.top_eigenvalues.notna().all()
    assert (bo.subspace_dim == (20 if "perobj" in method else 10)).all()
    assert (bo.n_candidates == 5_000).all()
    safe = not method.startswith("gitbo-scalarized")
    assert bo.p_feasible.notna().all() == safe and bo.fallback_used.notna().all() == safe


def test_an_interrupted_run_resumes_exactly(tmp_path, monkeypatch):
    """Stop after 1 iteration, restart to 2: identical to an uninterrupted run (zero loss)."""
    monkeypatch.setattr(problem, "simglucose_problem", lambda *a, **k: fake_problem(0))

    def argv(budget, d):
        return ["--method", "samo-gitbo", "--patient", "adult#001", "--seed", "0", "--budget",
                str(budget), "--n-initial", "8", "--anchor", "fallback", "--results-dir", str(d)]
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    assert run.main(argv(2, tmp_path / "a")) == 0
    assert run.main(argv(1, tmp_path / "b")) == 0 and run.main(argv(2, tmp_path / "b")) == 0
    a, b = (read_results(tmp_path / d / "samo-gitbo__adult-001__seed0__D32.parquet") for d in "ab")
    assert list(a.x) == list(b.x) and list(b.iteration) == list(range(10))


def test_baseline_cell_writes_its_run_file(tmp_path, monkeypatch):
    seen = {}

    def fake_simglucose_problem(patient, seed, n_jobs=-1, reference_point=None, anchor=None):
        seen["anchor"] = anchor
        return fake_problem(seed)

    monkeypatch.setattr(problem, "simglucose_problem", fake_simglucose_problem)
    argv = ["--method", "sobol", "--patient", "adult#001", "--seed", "0", "--budget", "2",
            "--n-initial", "3", "--anchor", "fallback", "--results-dir", str(tmp_path)]
    assert run.main(argv) == 0
    df = read_results(tmp_path / "sobol__adult-001__seed0__D32.parquet")
    assert len(df) == 5
    np.testing.assert_array_equal(seen["anchor"][28:32], 1.0)  # CF 1.5x fallback
    assert run.main(argv) == 0  # a re-run of a finished cell is a no-op
    assert len(read_results(tmp_path / "sobol__adult-001__seed0__D32.parquet")) == 5


@pytest.mark.parametrize("method", ["sobol", "samo-gitbo"])
def test_a_cell_already_running_is_refused(method, tmp_path, monkeypatch, capsys):
    """Every method, the one under test included, runs under its cell's lock (13 Oct incident)."""
    monkeypatch.setattr(problem, "simglucose_problem", lambda *a, **k: fake_problem(0))
    argv = ["--method", method, "--patient", "adult#001", "--seed", "0", "--budget", "2",
            "--n-initial", "3", "--results-dir", str(tmp_path)]
    with run_lock(run.cell_file(run.build_parser().parse_args(argv))):
        assert run.main(argv) == run.EXIT_BUSY
    assert "already running in another process" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.parquet"))
