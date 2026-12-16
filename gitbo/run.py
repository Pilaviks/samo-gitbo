"""CLI: one (method, patient, seed, D) -> rows appended to results.parquet.

The entry point (SPEC §4)
-------------------------
One invocation runs exactly one cell of the experiment grid and appends its rows. Everything
that schedules, parallelises or resumes work composes invocations of this; nothing else needs a
command line.

::

    python -m gitbo.run --method samo-gitbo --patient adult#001 --seed 0 --dimension 32
    python -m gitbo.run --method samo-gitbo --problem c2dtlz2 --seed 0 --dimension 30 --anchor fallback

Contract 2 — the results schema (SPEC §5)
------------------------------------------
Rows are **appended, never overwritten**, with one row per evaluation::

    method, patient, seed, dimension, iteration, x, f1, f2, c, feasible, wall_clock,
    subspace_dim, top_eigenvalues, subspace_alignment, weight_vector, p_feasible,
    filtered, fallback_used, git_sha, sim_version, scenario_id, timestamp

This module owns the provenance fields, because they can only be captured at the point of
running:

- ``git_sha`` — the commit that produced the row
- ``sim_version`` — the simglucose commit SHA, ``a6f6777...``, which is the simulator's
  identity; the nominal version string ``0.2.11`` is not
- ``scenario_id`` — from `scenario.py`, never improvised here
- ``timestamp``

These answer the questions a reviewer asks: how often the filter fired, how often the fallback
ran, which code produced the row, and which simulator and scenario it ran against.

The E2 grid (SPEC §7)
---------------------
5 methods x 3 patients x 5 seeds = 75 runs, 100 iterations each = 7,500 evaluations at ~3.3 s
= about 6.9 hours serial, under an hour on 8 cores. Parallelism is joblib across cores, sitting
on top of the cache and the pure ``evaluate_raw`` (contract 4).

Implementation notes
--------------------
- Rows go to the run's own file, `results.run_path` (``results/runs/...``); provenance is filled
  by `results.make_row`. A cell that is re-run **resumes**: the run file is its checkpoint.
- ``--threads`` (default 1) caps BLAS / OpenMP / torch threads, set before numpy or torch load.
  The grid launcher parallelises across cells, so one cell must not grab every core.
- E2 cells (``dimension == 32``) run on `problem.simglucose_problem`; E1 cells go to `harness`,
  with ``--problem`` (the run file's name field, so two E1 problems never share a file),
  ``--n-initial``, ``--anchor`` (E1 requires ``fallback``: its anchor) and ``--results-dir``.
- ``--device`` (default ``cpu``) is where the TabPFN models run, for the GIT-BO methods
  (Amendment 6). E2 ran on CPU; the baselines ignore it.
- **One process per cell.** The whole run holds `results.run_lock` on the cell's run file, for
  every method — the baselines, SAMO-GIT-BO and GIT-BO-scalarized (`optimize.py`) once wired
  here, and E1. A second process for a cell that is already running exits at once with
  ``EXIT_BUSY`` (13 Oct incident). Method code must write through `results.append_rows`
  to `results.run_path`, which refuses out-of-sequence iterations, so it is covered twice.
- Exit code 0 on success, ``EXIT_BUSY`` (3) if another process holds the cell, 1 on any other
  error (traceback on stderr), so a launcher can retry the 1s and not the 3s.
"""

import argparse
import os
import sys
import traceback

BASELINES = ("sobol", "qnehvi", "qparego")
_GITBO_BASE = ("samo-gitbo", "samo-gitbo-ab2-nofilter", "samo-gitbo-ab1-gp", "samo-gitbo-v1-perobj",
               "gitbo-scalarized")
GITBO_METHODS = _GITBO_BASE + tuple(f"{m}-s1" for m in _GITBO_BASE)  # `optimize.METHODS`; -s1: Amendment 7
METHODS = GITBO_METHODS + BASELINES
E2_DIMENSION = 32
EXIT_BUSY = 3


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser: ``--method``, ``--patient``, ``--seed``, ``--dimension``."""
    ap = argparse.ArgumentParser(prog="python -m gitbo.run", description=__doc__.splitlines()[0])
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--patient", default=None, help="E2 patient, e.g. adult#001 (E1: omit)")
    ap.add_argument("--problem", default="c2dtlz2", choices=("c2dtlz2", "c2dtlz2s"),
                    help="E1 problem; c2dtlz2s is the shifted one used for claims (Amendment 7). E2: ignored")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dimension", type=int, default=E2_DIMENSION)
    ap.add_argument("--budget", type=int, default=100, help="BO iterations after the initial design")
    ap.add_argument("--n-initial", type=int, default=None, help="initial design size (default: baselines.N_INITIAL)")
    ap.add_argument("--anchor", choices=("none", "fallback"), default="none",
                    help="evaluate the safety fallback first in every method (decision pending)")
    ap.add_argument("--n-jobs", type=int, default=1, help="parallel evaluations inside the run")
    ap.add_argument("--threads", type=int, default=1, help="BLAS/OpenMP/torch threads for this run")
    ap.add_argument("--results-dir", default=None, help="run files go here (default results/runs)")
    ap.add_argument("--device", default="cpu", help="torch device for TabPFN, e.g. cuda (default cpu)")
    return ap


def _limit_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    import torch

    torch.set_num_threads(n)


def cell_file(args):
    """The run file of the cell ``args`` names; its run lock sits next to it."""
    from gitbo.results import RUNS_DIR, run_path

    patient = args.patient if args.dimension == E2_DIMENSION else args.problem  # E1: the problem name
    return run_path(args.method, patient, args.seed, args.dimension, args.results_dir or RUNS_DIR)


def _run_e2(args) -> None:
    from gitbo import baselines
    from gitbo.problem import simglucose_problem
    from gitbo.safety import fallback_protocol

    if args.patient is None:
        raise SystemExit("E2 (dimension 32) needs --patient")
    anchor = fallback_protocol() if args.anchor == "fallback" else None  # CF 1.5x (Amendment 2)
    problem = simglucose_problem(args.patient, args.seed, n_jobs=args.n_jobs, anchor=anchor)
    n_initial = baselines.N_INITIAL if args.n_initial is None else args.n_initial
    if args.method in BASELINES:
        run = dict(sobol=baselines.sobol, qnehvi=baselines.qnehvi, qparego=baselines.qparego)[args.method]
        run(problem, args.budget, n_initial=n_initial, results_path=cell_file(args))
    else:
        from gitbo.optimize import optimize

        optimize(problem, args.method, args.budget, n_initial, results_path=cell_file(args),
                 device=args.device)


def main(argv: list[str] | None = None) -> int:
    """Run one grid cell and append its rows. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    _limit_threads(args.threads)
    from gitbo.results import Busy, run_lock

    try:
        with run_lock(cell_file(args)):
            if args.dimension == E2_DIMENSION:
                _run_e2(args)
            else:
                from gitbo import harness

                harness.run_e1(args.method, args.dimension, args.seed, args.budget,
                               n_initial=args.n_initial, anchor=args.anchor,
                               results_path=cell_file(args), device=args.device, problem=args.problem)
    except Busy as e:
        print(f"refusing to run: {e}", file=sys.stderr)
        return EXIT_BUSY
    except Exception:  # noqa: BLE001 — the launcher reads the exit code and retries
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
