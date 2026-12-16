"""Are the runs alive? One line per E2 cell, for the run-alive checks (SPEC §13).

    .venv/bin/python experiments/run_status.py                     # baselines + every started method
    .venv/bin/python experiments/run_status.py --methods samo-gitbo --stall-min 20

States: ``done`` (exactly all rows, iterations ``0..n-1``), ``running`` (new row within
``--stall-min`` minutes), ``STALLED`` (rows stopped arriving: look at ``results/logs/<cell>.log``),
``missing`` (no run file yet), ``ERROR`` (duplicated or out-of-order iterations, or more rows than
the cell can have: two writers, as in the 13 Oct incident). Exits 1 if any cell is in ERROR.
By default the baselines are listed, plus every other method with at least one run file, so a
method not launched yet does not show up as fifteen ``missing`` cells.
Also counts unsafe evaluations (c > tau) per method, and warnings in the logs from iterations that
fell back to a random point.
"""

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from gitbo.baselines import N_INITIAL
from gitbo.problem import PATIENTS
from gitbo.results import RUNS_DIR, read_results, run_path, run_problems

LOGS = Path(__file__).resolve().parents[1] / "results" / "logs"
BASELINES = ["sobol", "qnehvi", "qparego"]


def started_methods(results_dir: Path) -> list[str]:
    """The baselines, then every other method with a run file in ``results_dir``, sorted."""
    found = {f.name.split("__")[0] for f in results_dir.glob("*__*.parquet")}
    return BASELINES + sorted(found - set(BASELINES))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=None,
                    help="default: the baselines plus every method with a run file")
    ap.add_argument("--patients", nargs="+", default=list(PATIENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--n-initial", type=int, default=N_INITIAL)
    ap.add_argument("--stall-min", type=float, default=15.0)
    ap.add_argument("--results-dir", type=Path, default=RUNS_DIR)
    args = ap.parse_args()
    if args.methods is None:
        args.methods = started_methods(args.results_dir)

    total, now = args.n_initial + args.budget, datetime.now(timezone.utc)
    counts = dict(done=0, running=0, STALLED=0, missing=0, ERROR=0)
    unsafe: dict[str, list[int]] = {m: [0, 0] for m in args.methods}
    print(f"{'cell':<48}{'rows':>9}  {'last row':>10}  state")
    for m in args.methods:
        for p in args.patients:
            for s in args.seeds:
                path = run_path(m, p, s, 32, args.results_dir)
                if not path.exists():
                    state, rows, age = "missing", 0, ""
                else:
                    df = read_results(path)
                    rows = len(df)
                    minutes = (now - df.timestamp.max()).total_seconds() / 60
                    age = f"{minutes:.0f} min"
                    problems = run_problems(df, total)
                    if problems:
                        state = "ERROR: " + "; ".join(problems)
                    elif rows == total:
                        state = "done"
                    else:
                        state = "running" if minutes <= args.stall_min else "STALLED"
                    unsafe[m][0] += int((~df.feasible).sum())
                    unsafe[m][1] += rows
                counts[state.split(":")[0]] += 1
                print(f"{path.stem:<48}{rows:>4}/{total:<4}  {age:>10}  {state}")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    for m, (bad, n) in unsafe.items():
        if n:
            print(f"{m}: {bad} unsafe evaluations of {n} ({bad / n:.1%})")
    procs = subprocess.run(["pgrep", "-f", "gitbo.run"], capture_output=True, text=True).stdout.split()
    print(f"gitbo.run processes alive: {len(procs)}")
    if LOGS.exists():
        fallbacks = sum(f.read_text(errors="ignore").count("evaluating a random point") for f in LOGS.glob("*.log"))
        print(f"iterations that fell back to a random point (all logs): {fallbacks}")
    if counts["ERROR"]:
        sys.exit(f"{counts['ERROR']} cells in ERROR")


if __name__ == "__main__":
    main()
