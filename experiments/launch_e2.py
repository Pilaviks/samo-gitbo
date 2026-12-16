"""Launch the E2 grid: every (method, patient, seed) cell via `python -m gitbo.run`, in parallel.

Unattended by design: each cell runs in its own process with one thread, at most
``--workers`` at a time; a failed cell is retried (its run file is its checkpoint, so a retry
resumes and loses nothing); finished cells are skipped, so re-running this script after a crash,
a reboot or a power cut simply continues. On macOS the machine is kept awake with ``caffeinate`` for as long as
the launcher lives. Logs: ``results/logs/<cell>.log`` (git-ignored). Progress: `run_status.py`.

    .venv/bin/python experiments/launch_e2.py --methods sobol qnehvi qparego --budget 100

Guards (after the 13 Oct double-launch incident)
--------------------------------------------------------
- **One launcher per results directory**: a second one exits at once (lock
  ``<results-dir>/.launch_e2.lock``, held for the launcher's lifetime).
- **No orphans.** Cells run in their own session, so Ctrl-C reaches the launcher only; on
  SIGINT, SIGTERM or SIGHUP the launcher stops starting cells, terminates every running cell
  (SIGKILL after 10 s) and only then exits. If the launcher itself is SIGKILLed, the cells' own
  run locks (`run.py`) still stop a later launcher from writing a second copy of a running cell.
- **Counts are checked, not trusted.** A cell is done only with exactly ``n_initial + budget`` rows
  and iterations ``0..n-1``. A run file with duplicated iterations or too many rows is reported
  as ERROR and not run; one whose rows are short after its process exits is ERROR too.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from gitbo.baselines import N_INITIAL
from joblib import Parallel, delayed

from gitbo.cache import cached_evaluate
from gitbo.problem import PATIENTS, REFERENCE_SEEDS
from gitbo.results import RUNS_DIR, Busy, exclusive, read_results, run_path, run_problems
from gitbo.run import EXIT_BUSY
from gitbo.scenario import SCENARIO_ID

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "results" / "logs"
GRACE_S = 10.0

_children: set[subprocess.Popen] = set()
_children_lock = threading.Lock()
_stopping = threading.Event()


def cell_name(method: str, patient: str, seed: int) -> str:
    return run_path(method, patient, seed, 32).stem


def cell_check(method: str, patient: str, seed: int, runs_dir: Path, total: int) -> tuple[int, list[str]]:
    """Rows in the cell's run file and what is wrong with them (`results.run_problems`)."""
    p = run_path(method, patient, seed, 32, runs_dir)
    if not p.exists():
        return 0, []
    df = read_results(p)
    return len(df), run_problems(df, total)


def start_child(cmd: list[str], **kw) -> subprocess.Popen | None:
    """Start a cell in its own session and track it; ``None`` once the launcher is stopping."""
    with _children_lock:
        if _stopping.is_set():
            return None
        p = subprocess.Popen(cmd, start_new_session=True, **kw)
        _children.add(p)
        return p


def wait_child(p: subprocess.Popen) -> int:
    code = p.wait()
    with _children_lock:
        _children.discard(p)
    return code


def stop_children(grace: float = GRACE_S) -> int:
    """Stop starting cells; SIGTERM every running one, SIGKILL what is left after ``grace`` s."""
    _stopping.set()
    with _children_lock:
        live = [p for p in _children if p.poll() is None]
    for p in live:
        p.terminate()
    deadline = time.monotonic() + grace
    for p in live:
        try:
            p.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    return len(live)


def _on_signal(signum, frame) -> None:
    print(f"\n{signal.Signals(signum).name}: stopping; terminating running cells ...", flush=True)
    n = stop_children()
    print(f"terminated {n} cells; exiting", flush=True)
    raise SystemExit(128 + signum)


def install_signal_handlers() -> None:
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _on_signal)


def prewarm_reference_points(patients) -> None:
    """Evaluate the default protocol on every patient x seed once, in parallel, before any cell
    starts, so the cells do not all race to compute the same reference point."""
    x0 = np.full(32, 0.5)
    jobs = [(p, s) for p in patients for s in REFERENCE_SEEDS]
    Parallel(n_jobs=-1)(delayed(cached_evaluate)(x0, p, s, scenario_id=SCENARIO_ID) for p, s in jobs)


def run_cell(cell: tuple, args) -> tuple[str, int | None, int, list[str]]:
    method, patient, seed = cell
    name = cell_name(method, patient, seed)
    cmd = [sys.executable, "-m", "gitbo.run", "--method", method, "--patient", patient,
           "--seed", str(seed), "--budget", str(args.budget), "--n-initial", str(args.n_initial),
           "--anchor", args.anchor, "--threads", "1", "--n-jobs", "1",
           "--results-dir", str(args.results_dir)]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    code = None  # None: never started, the launcher was stopping
    for attempt in range(1, args.retries + 2):
        with open(LOGS / f"{name}.log", "a") as log:
            log.write(f"\n=== attempt {attempt} at {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
            log.flush()
            p = start_child(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            if p is None:
                break
            code = wait_child(p)
        if code in (0, EXIT_BUSY) or _stopping.wait(min(60, 5 * attempt)):
            break
    total = args.n_initial + args.budget
    return (name, code, *cell_check(method, patient, seed, args.results_dir, total))


def status(code: int | None, n: int, problems: list[str], total: int) -> str:
    if code is None:
        return "NOT RUN (launcher stopping)"
    if code == EXIT_BUSY:
        return "BUSY: another process is running this cell"
    if problems:
        return "ERROR: " + "; ".join(problems)
    if code != 0:
        return f"FAILED (exit {code})"
    if n != total:
        return f"ERROR: {n} rows, expected {total}"
    return "done"


def select_cells(args) -> list[tuple[str, str, int]]:
    """``--cells method:patient:seed ...`` if given, else methods x patients x seeds."""
    if args.cells:
        out = []
        for spec in args.cells:
            m, p, s = spec.split(":")
            out.append((m, p, int(s)))
        return out
    return [(m, p, s) for m in args.methods for p in args.patients for s in args.seeds]


def print_commands(args) -> None:
    """The exact `gitbo.run` command per cell, and the one launcher command for this subset."""
    cells = select_cells(args)
    print(f"# {len(cells)} cells; one launcher command for all of them:")
    print(" ".join([".venv/bin/python", "experiments/launch_e2.py", "--cells",
                    *[f"{m}:{p}:{s}" for m, p, s in cells], "--budget", str(args.budget),
                    "--n-initial", str(args.n_initial), "--anchor", args.anchor,
                    "--workers", str(args.workers)]))
    print("# or per cell:")
    for m, p, s in cells:
        print(f".venv/bin/python -m gitbo.run --method {m} --patient {p} --seed {s} "
              f"--budget {args.budget} --n-initial {args.n_initial} --anchor {args.anchor} --threads 1")


def launch(args) -> None:
    install_signal_handlers()
    if sys.platform == "darwin":  # keep the machine awake while this process lives
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    LOGS.mkdir(parents=True, exist_ok=True)

    total = args.n_initial + args.budget
    cells = select_cells(args)
    todo, failed, complete = [], [], 0
    for c in cells:
        n, problems = cell_check(*c, args.results_dir, total)
        if problems:  # a resume would refuse it anyway; say so now, loudly
            print(f"{cell_name(*c)}: {n}/{total} rows, ERROR: {'; '.join(problems)}; not run", flush=True)
            failed.append(cell_name(*c))
        elif n >= total:
            complete += 1
        else:
            todo.append(c)
    print(f"{len(cells)} cells, {complete} already complete, {len(failed)} with errors (not run), "
          f"{len(todo)} to run; {args.workers} workers; {total} evaluations per cell", flush=True)
    t = time.time()
    prewarm_reference_points(args.patients)
    print(f"reference points ready ({time.time() - t:.0f} s)", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for name, code, n, problems in ex.map(lambda c: run_cell(c, args), todo):
            s = status(code, n, problems, total)
            print(f"{time.strftime('%H:%M:%S')}  {name}: {n}/{total} rows, {s}", flush=True)
            if s != "done":
                failed.append(name)
    print(f"finished in {(time.time() - t) / 3600:.2f} h; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["sobol", "qnehvi", "qparego"])
    ap.add_argument("--cells", nargs="+", default=None, metavar="METHOD:PATIENT:SEED",
                    help="an explicit subset of cells; overrides --methods/--patients/--seeds")
    ap.add_argument("--dry-run", action="store_true", help="print the commands for these cells and exit")
    ap.add_argument("--patients", nargs="+", default=list(PATIENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--n-initial", type=int, default=N_INITIAL)
    ap.add_argument("--anchor", choices=("none", "fallback"), default="none")
    ap.add_argument("--workers", type=int, default=3, help="cells at once (3 fit in 8 GB of RAM)")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--results-dir", type=Path, default=RUNS_DIR)
    args = ap.parse_args()
    if args.dry_run:
        print_commands(args)
        return
    try:
        with exclusive(Path(args.results_dir) / ".launch_e2.lock", "the E2 launcher"):
            launch(args)
    except Busy as e:
        sys.exit(f"refusing to start: {e}")


if __name__ == "__main__":
    main()
