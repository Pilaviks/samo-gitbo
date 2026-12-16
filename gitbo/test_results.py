import numpy as np
import pandas as pd
import pytest
from joblib import Parallel, delayed

from gitbo import scenario
from gitbo.cache import SIM_VERSION
from gitbo.fake import fake_evaluate
from gitbo import results
from gitbo.results import (COLUMNS, Busy, OutOfSequence, append_rows, decode, exclusive, make_row,
                           merge_runs, read_results, run_lock, run_path, run_problems)


def fake_rows(n: int, method: str = "sobol", start: int = 0, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed + start)
    rows = []
    for i in range(start, start + n):
        x = rng.random(32)
        f1, f2, c = fake_evaluate(x, "adult#001", seed)
        rows.append(dict(method=method, patient="adult#001", seed=seed, dimension=32, iteration=i,
                         x=x, f1=f1, f2=f2, c=c, wall_clock=0.1))
    return rows


def test_twenty_fake_rows_round_trip(tmp_path):
    path = tmp_path / "results.parquet"
    rows = fake_rows(20)
    assert append_rows(rows, path) == 20
    df = read_results(path)
    assert tuple(df.columns) == COLUMNS and len(df) == 20
    np.testing.assert_array_equal(df["f1"], [r["f1"] for r in rows])
    np.testing.assert_array_equal(df["c"], [r["c"] for r in rows])
    np.testing.assert_array_equal(np.stack(decode(df["x"])), np.stack([r["x"] for r in rows]))
    assert (df["feasible"] == (df["c"] <= 0.04)).all()
    assert df["p_feasible"].isna().all() and df["subspace_dim"].isna().all()
    assert str(df["subspace_dim"].dtype) == "Int64" and str(df["fallback_used"].dtype) == "boolean"
    assert decode(df["weight_vector"]) == [None] * 20  # nulls decode, not crash
    assert df["fallback_used"].isna().all()  # nulls, not omitted
    assert (df["sim_version"] == SIM_VERSION).all()
    assert (df["scenario_id"] == scenario.SCENARIO_ID).all()
    assert df["git_sha"].str.len().min() >= 40
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_append_never_touches_old_rows(tmp_path):
    path = tmp_path / "results.parquet"
    append_rows(fake_rows(5), path)
    before = read_results(path)
    append_rows(fake_rows(3, start=5), path)
    after = read_results(path)
    assert len(after) == 8
    pd.testing.assert_frame_equal(after.iloc[:5].reset_index(drop=True), before)


def test_optional_fields_are_stored(tmp_path):
    path = tmp_path / "results.parquet"
    row = fake_rows(1)[0] | dict(subspace_dim=10, top_eigenvalues=[3.0, 2.0, 1.0],
                                 subspace_alignment=0.42, weight_vector=[0.3, 0.7],
                                 p_feasible=0.91, filtered=17, n_candidates=1000, fallback_used=False)
    append_rows([row], path)
    df = read_results(path)
    assert df.loc[0, "subspace_dim"] == 10 and df.loc[0, "filtered"] == 17
    assert df.loc[0, "n_candidates"] == 1000
    assert df.loc[0, "p_feasible"] == 0.91 and df.loc[0, "fallback_used"] == False  # noqa: E712
    np.testing.assert_array_equal(decode(df["top_eigenvalues"])[0], [3.0, 2.0, 1.0])
    assert decode(df["subspace_alignment"])[0] == 0.42


def test_rejects_bad_rows():
    good = fake_rows(1)[0]
    with pytest.raises(ValueError, match="unknown"):
        make_row(**good, extra=1)
    with pytest.raises(ValueError, match="missing"):
        make_row(**{k: v for k, v in good.items() if k != "c"})
    with pytest.raises(ValueError, match="disagrees"):
        make_row(**good | dict(c=0.10, feasible=True))
    with pytest.raises(ValueError, match="n_candidates"):
        make_row(**good | dict(filtered=11, n_candidates=10))


def _append_batch(path, k):
    return append_rows(fake_rows(5, seed=k), path)  # eight runs (seeds) sharing one file


def test_concurrent_appends_lose_nothing(tmp_path):
    path = tmp_path / "results.parquet"
    Parallel(n_jobs=4)(delayed(_append_batch)(path, k) for k in range(8))
    df = read_results(path)
    assert len(df) == 40
    assert all(list(g.iteration) == list(range(5)) for _, g in df.groupby("seed"))


def test_git_sha_marks_uncommitted_code_but_not_results(monkeypatch, tmp_path):
    import subprocess
    from gitbo import results
    results.git_sha.cache_clear()
    sha = results.git_sha()
    head = subprocess.run(["git", "-C", str(results.REPO), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    code_dirty = subprocess.run(["git", "-C", str(results.REPO), "status", "--porcelain", "--",
                                 *results.CODE_PATHS], capture_output=True, text=True).stdout.strip()
    assert sha == head + ("+dirty" if code_dirty else "")
    assert "results" not in results.CODE_PATHS


def test_feasible_boundary_is_inclusive():
    row = make_row(**fake_rows(1)[0] | dict(c=0.04))
    assert row["feasible"] is True


@pytest.mark.parametrize("bad", [dict(f1=float("nan")), dict(seed=1.5), dict(x="not json"),
                                 dict(x=np.zeros((4, 8))), dict(timestamp=pd.Timestamp("2026-10-09 12:00"))])
def test_rejects_malformed_values(bad):
    with pytest.raises((ValueError, TypeError)):
        make_row(**fake_rows(1)[0] | bad)


def test_crash_mid_write_keeps_old_rows(tmp_path, monkeypatch):
    path = tmp_path / "results.parquet"
    append_rows(fake_rows(5), path)
    before = read_results(path)

    def broken(table, where):
        open(where, "wb").write(b"PAR1 garbage")  # a partial file, then the crash
        raise OSError("disk died")

    monkeypatch.setattr(results.pq, "write_table", broken)
    with pytest.raises(OSError):
        append_rows(fake_rows(3, start=5), path)
    pd.testing.assert_frame_equal(read_results(path), before)
    assert not list(tmp_path.glob(".*.tmp"))


def test_run_files_and_merge(tmp_path):
    runs = tmp_path / "runs"
    a = run_path("sobol", "adult#001", 0, 32, runs)
    b = run_path("samo-gitbo", "adult#001", 0, 32, runs)
    assert a.name == "sobol__adult-001__seed0__D32.parquet"
    append_rows(fake_rows(4), a)
    append_rows(fake_rows(3, method="samo-gitbo"), b)
    out = tmp_path / "results.parquet"
    assert merge_runs(runs, out) == 7
    merged = read_results(out)
    pd.testing.assert_frame_equal(merged, read_results(runs))
    assert list(merged["method"]) == ["samo-gitbo"] * 3 + ["sobol"] * 4  # sorted by file name


# --- one writer per run (13 Oct double-launch incident) ------------------------------


def test_append_refuses_a_second_writer(tmp_path):
    """The incident: two processes both hold 20 rows and both append iterations 20..29."""
    path = tmp_path / "run.parquet"
    append_rows(fake_rows(20), path)
    append_rows(fake_rows(10, start=20), path)  # writer A
    before = read_results(path)
    with pytest.raises(OutOfSequence, match="incoming iteration 20, expected 30"):
        append_rows(fake_rows(10, start=20), path)  # writer B: refused, nothing written
    pd.testing.assert_frame_equal(read_results(path), before)


@pytest.mark.parametrize("start, n", [(6, 2), (4, 2), (0, 1)])
def test_append_refuses_gaps_and_overlaps(tmp_path, start, n):
    path = tmp_path / "run.parquet"
    append_rows(fake_rows(5), path)
    with pytest.raises(OutOfSequence):
        append_rows(fake_rows(n, start=start), path)
    assert len(read_results(path)) == 5


def test_append_refuses_a_non_consecutive_batch_and_a_new_run_not_at_zero(tmp_path):
    path = tmp_path / "run.parquet"
    rows = fake_rows(3)
    rows[2]["iteration"] = 5
    with pytest.raises(OutOfSequence):
        append_rows(rows, path)
    with pytest.raises(OutOfSequence, match="expected 0"):
        append_rows(fake_rows(2, start=3), path)
    assert not path.exists()


def test_append_tracks_each_run_in_a_shared_file_separately(tmp_path):
    path = tmp_path / "results.parquet"
    append_rows(fake_rows(3, seed=0), path)
    append_rows(fake_rows(2, seed=1), path)  # another run starts at 0
    append_rows(fake_rows(2, seed=0, start=3), path)  # the first one continues
    with pytest.raises(OutOfSequence):
        append_rows(fake_rows(1, seed=1, start=3), path)


def test_run_problems():
    df = pd.DataFrame(dict(iteration=list(range(6))))
    assert run_problems(df, total=6) == [] and run_problems(df, total=10) == []
    assert run_problems(df, total=5) == ["6 rows, more than 5"]
    dup = pd.DataFrame(dict(iteration=[0, 1, 2, 3, 2, 3]))
    assert run_problems(dup) == ["2 duplicated iterations"]
    assert run_problems(pd.DataFrame(dict(iteration=[0, 2, 1]))) == ["iterations are not 0..2 in order"]


def test_run_lock_is_exclusive_and_released(tmp_path):
    f = tmp_path / "sobol__adult-001__seed0__D32.parquet"
    with run_lock(f):
        assert (tmp_path / ".sobol__adult-001__seed0__D32.run.lock").exists()
        with pytest.raises(Busy, match="cell sobol__adult-001__seed0__D32"):
            with run_lock(f):
                pass
    with run_lock(f):  # released on exit
        pass


def test_lock_dies_with_its_holder(tmp_path):
    import subprocess
    import sys
    lock = tmp_path / ".x.lock"
    holder = subprocess.Popen([sys.executable, "-c", (
        "import sys, time; from gitbo.results import exclusive\n"
        f"with exclusive({str(lock)!r}, 'x'):\n    print('held', flush=True); time.sleep(60)")],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(Busy):
            with exclusive(lock, "x"):
                pass
    finally:
        holder.kill()
        holder.wait()
    with exclusive(lock, "x"):  # no stale lock after a SIGKILL
        pass
