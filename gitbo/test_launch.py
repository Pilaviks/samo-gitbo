"""The E2 launcher's guards (experiments/launch_e2.py; 13 Oct double-launch incident)."""

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gitbo.results import exclusive

LAUNCHER = Path(__file__).resolve().parents[1] / "experiments" / "launch_e2.py"


def load_launcher():
    spec = importlib.util.spec_from_file_location("launch_e2", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_second_launcher_refuses_to_start(tmp_path):
    with exclusive(tmp_path / ".launch_e2.lock", "the E2 launcher"):
        r = subprocess.run([sys.executable, str(LAUNCHER), "--results-dir", str(tmp_path)],
                           capture_output=True, text=True, timeout=120)
    assert r.returncode == 1
    assert "refusing to start" in r.stderr and "already running" in r.stderr


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_terminates_the_cells_before_the_launcher_exits(sig):
    script = (
        "import importlib.util, sys, time\n"
        f"spec = importlib.util.spec_from_file_location('launch_e2', {str(LAUNCHER)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m.install_signal_handlers()\n"
        "p = m.start_child([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "print(p.pid, flush=True)\n"
        "time.sleep(120)\n")
    launcher = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    child = int(launcher.stdout.readline())
    assert _alive(child)
    launcher.send_signal(sig)
    assert launcher.wait(timeout=30) == 128 + sig
    deadline = time.monotonic() + 5
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(child), "a cell outlived its launcher"


def test_status_reports_wrong_counts_as_errors():
    m = load_launcher()
    assert m.status(0, 120, [], 120) == "done"
    assert m.status(0, 110, [], 120).startswith("ERROR: 110 rows")
    assert m.status(0, 220, ["100 duplicated iterations", "220 rows, more than 120"], 120).startswith("ERROR")
    assert m.status(m.EXIT_BUSY, 20, [], 120).startswith("BUSY")
    assert m.status(1, 20, [], 120) == "FAILED (exit 1)"


def test_cell_check_flags_a_doubly_written_run(tmp_path):
    from gitbo.results import _write_atomic, append_rows, run_path
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gitbo.test_results import fake_rows

    m = load_launcher()
    f = run_path("sobol", "adult#001", 0, 32, tmp_path)
    append_rows(fake_rows(4), f)
    t = pq.read_table(f)
    _write_atomic(pa.concat_tables([t, t.slice(2)]), f)  # what two writers left behind
    n, problems = m.cell_check("sobol", "adult#001", 0, tmp_path, total=4)
    assert n == 6 and "2 duplicated iterations" in problems
