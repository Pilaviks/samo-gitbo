"""The results file: one row per evaluation, appended, never overwritten (contract 2).

Contract 2 — the results schema (SPEC §5)
------------------------------------------
::

    method, patient, seed, dimension, iteration, x, f1, f2, c, feasible, wall_clock,
    subspace_dim, top_eigenvalues, subspace_alignment, weight_vector, p_feasible,
    filtered, n_candidates, fallback_used, git_sha, sim_version, scenario_id, timestamp

``n_candidates`` was added on 9 Oct: with ``filtered`` it gives the filter's rejection
rate, ``filtered / n_candidates``. One schema for every method. Fields a method has no value for are written as nulls, never
omitted (`baselines.py`). The file *is* the experiment and is committed; figures read it only.

How the columns are filled
--------------------------
- **Required from the caller:** ``method, patient, seed, dimension, iteration, x, f1, f2, c,
  wall_clock``.
- **Optional, null if absent:** ``subspace_dim, top_eigenvalues, subspace_alignment,
  weight_vector, p_feasible, filtered, n_candidates, fallback_used``. ``filtered`` is the number
  of candidates the hard filter removed that iteration (so "the filter fired" is
  ``filtered > 0``) out of ``n_candidates`` scored; ``filtered <= n_candidates`` is enforced.
- **Computed here:** ``feasible = c <= TAU``. If the caller passes it, it must agree.
- **Provenance, filled here unless passed:** ``git_sha`` (HEAD, with ``+dirty`` if the *code* —
  ``gitbo/``, ``experiments/``, the pins — differs from it, untracked files included; the results
  files themselves change on every append and do not count), ``sim_version`` (`cache.SIM_VERSION`), ``scenario_id``
  (`scenario.SCENARIO_ID`), ``timestamp`` (UTC). E1 synthetic runs pass their own
  ``scenario_id``.
- Array fields (``x``, ``top_eigenvalues``, ``subspace_alignment``, ``weight_vector``) are stored
  as JSON text, so every method shares one column type whatever the array length.

Where rows go: one file per run, merged for the figures
--------------------------------------------------------
Each run — one ``(method, patient, seed, dimension)`` cell — appends to **its own** file,
`run_path` -> ``results/runs/<method>__<patient>__seed<s>__D<d>.parquet``. A file therefore has a
single writer, which is what makes this safe across processes, terminals with different temp
dirs, and machines (a local machine for E2, Colab with Drive for E1), where no lock is reliable. A
damaged file costs one run, not the experiment. `merge_runs` concatenates every run file into
``results/results.parquet`` — the committed file the figure scripts read — deterministically.

Appending safely
----------------
Parquet cannot be appended in place, so an append reads the file, adds the new rows after the
old ones, writes a temporary file next to it, fsyncs it, moves it into place with
``os.replace`` (atomic) and fsyncs the directory. An exclusive ``flock`` on a lock file next to
the results file (``.<name>.lock``, git-ignored) serialises any writers on one machine that do
share a file. Old rows are never modified, reordered or dropped; `test_results.py` checks that,
including a crash in the middle of a write.

One writer per run, enforced (after the 13 Oct double-launch incident)
-------------------------------------------------------------------------------
The flock above makes each append atomic; it does not stop two processes from running the same
cell and both appending iterations 20..119 — which is exactly what happened when two launchers
overlapped. Two guards close that:

- **Sequence check in `append_rows`.** Under the lock, each run's incoming iterations must be
  consecutive and start at that run's last iteration in the file + 1 (0 for a run not yet in the
  file). Anything else raises `OutOfSequence` and writes nothing. Every writer — the baselines,
  the method (`optimize.py`), E1 — goes through `append_rows`, so every writer is covered.
- **Run lock.** `run_lock` holds a non-blocking exclusive flock on ``.<cell>.run.lock`` next to
  the run file for the whole run (`run.py`); a second process for the same cell gets `Busy` and
  exits at once. The OS drops the lock when its holder dies, so a crash never leaves it stale.
"""

import fcntl
import json
import math
import numbers
import os
import re
import subprocess
import tempfile
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gitbo import scenario
from gitbo.cache import SIM_VERSION
from gitbo.feasibility import TAU

REPO = Path(__file__).resolve().parents[1]
RESULTS_PATH: Path = REPO / "results" / "results.parquet"
RUNS_DIR: Path = REPO / "results" / "runs"
CODE_PATHS = ("gitbo", "requirements.txt", "pyproject.toml")  # what produces a row

SCHEMA = pa.schema([
    ("method", pa.string()),
    ("patient", pa.string()),
    ("seed", pa.int64()),
    ("dimension", pa.int64()),
    ("iteration", pa.int64()),
    ("x", pa.string()),
    ("f1", pa.float64()),
    ("f2", pa.float64()),
    ("c", pa.float64()),
    ("feasible", pa.bool_()),
    ("wall_clock", pa.float64()),
    ("subspace_dim", pa.int64()),
    ("top_eigenvalues", pa.string()),
    ("subspace_alignment", pa.string()),
    ("weight_vector", pa.string()),
    ("p_feasible", pa.float64()),
    ("filtered", pa.int64()),
    ("n_candidates", pa.int64()),
    ("fallback_used", pa.bool_()),
    ("git_sha", pa.string()),
    ("sim_version", pa.string()),
    ("scenario_id", pa.string()),
    ("timestamp", pa.timestamp("us", tz="UTC")),
])
COLUMNS: tuple[str, ...] = tuple(SCHEMA.names)

REQUIRED = ("method", "patient", "seed", "dimension", "iteration", "x", "f1", "f2", "c", "wall_clock")
OPTIONAL = ("subspace_dim", "top_eigenvalues", "subspace_alignment", "weight_vector",
            "p_feasible", "filtered", "n_candidates", "fallback_used")
JSON_FIELDS = ("x", "top_eigenvalues", "subspace_alignment", "weight_vector")


@lru_cache(maxsize=1)
def git_sha() -> str:
    """HEAD of this repository, ``+dirty`` if the code differs from it; ``unknown`` without git."""
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", *CODE_PATHS],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        warnings.warn(f"git_sha unavailable, rows will say 'unknown': {e}")  # e.g. Drive ownership
        return "unknown"
    return sha + ("+dirty" if dirty else "")


def _json(v: Any, name: str) -> str | None:
    if v is None:
        return None
    a = np.asarray(json.loads(v) if isinstance(v, str) else v, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} has non-finite values")
    return json.dumps(a.tolist())


def make_row(**fields: Any) -> dict:
    """Validate one evaluation's fields and fill the computed and provenance columns."""
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown result fields: {sorted(unknown)}")
    missing = [k for k in REQUIRED if fields.get(k) is None]
    if missing:
        raise ValueError(f"missing required result fields: {missing}")

    row = {k: fields.get(k) for k in COLUMNS}
    for k in ("seed", "dimension", "iteration"):
        if isinstance(row[k], bool) or not isinstance(row[k], numbers.Integral):
            raise ValueError(f"{k} must be an int, got {row[k]!r}")
    for k in ("f1", "f2", "c", "wall_clock"):
        if not math.isfinite(float(row[k])):
            raise ValueError(f"{k} must be finite, got {row[k]!r}")
    if row["filtered"] is not None and row["n_candidates"] is not None \
            and not 0 <= row["filtered"] <= row["n_candidates"]:
        raise ValueError(f"filtered={row['filtered']} outside [0, n_candidates={row['n_candidates']}]")
    c = float(row["c"])
    feasible = bool(c <= TAU)
    if row["feasible"] is not None and bool(row["feasible"]) != feasible:
        raise ValueError(f"feasible={row['feasible']} disagrees with c={c} and tau={TAU}")
    row["feasible"] = feasible
    for k in JSON_FIELDS:
        row[k] = _json(row[k], k)
    if np.asarray(json.loads(row["x"])).ndim != 1:
        raise ValueError("x must be one-dimensional")
    row["git_sha"] = row["git_sha"] or git_sha()
    row["sim_version"] = row["sim_version"] or SIM_VERSION
    row["scenario_id"] = row["scenario_id"] or scenario.SCENARIO_ID
    row["timestamp"] = row["timestamp"] or datetime.now(timezone.utc)
    if row["timestamp"].tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")  # naive would be stored as if UTC
    return row


def run_path(method: str, patient: str, seed: int, dimension: int, root: Path = RUNS_DIR) -> Path:
    """The results file of one run: its single writer appends here."""
    def safe(s) -> str:
        return re.sub(r"[^A-Za-z0-9._-]", "-", str(s))  # 'adult#001' -> 'adult-001'
    return Path(root) / f"{safe(method)}__{safe(patient)}__seed{int(seed)}__D{int(dimension)}.parquet"


@contextmanager
def _locked(path: Path):
    """Exclusive lock for appends to ``path``, on ``.<name>.lock`` next to it (git-ignored)."""
    with open(path.with_name(f".{path.name}.lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Busy(RuntimeError):
    """Another live process holds this lock."""


@contextmanager
def exclusive(lock_file: Path, what: str):
    """Hold a non-blocking exclusive flock on ``lock_file`` for the block, or raise `Busy` at once.

    Released when the block exits or the process dies, so a crash never leaves a stale lock.
    """
    lock_file = Path(lock_file)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    f = open(lock_file, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise Busy(f"{what} is already running in another process (lock {lock_file})") from None
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def run_lock(run_file: Path):
    """The whole-run lock of one cell: ``.<cell>.run.lock`` next to its run file (git-ignored)."""
    run_file = Path(run_file)
    return exclusive(run_file.with_name(f".{run_file.stem}.run.lock"), f"cell {run_file.stem}")


class OutOfSequence(ValueError):
    """Rows whose iterations do not continue their run in the file: almost surely a second writer."""


RUN_KEY = ("method", "patient", "seed", "dimension")


def _check_sequence(new: list[dict], old: pa.Table | None, path: Path) -> None:
    last: dict = {}
    if old is not None and old.num_rows:
        o = old.select([*RUN_KEY, "iteration"]).to_pandas()
        last = o.groupby(list(RUN_KEY)).iteration.max().to_dict()
    expect: dict = {}
    for r in new:
        k = tuple(r[c] for c in RUN_KEY)
        want = expect.get(k, last.get(k, -1) + 1)
        if r["iteration"] != want:
            raise OutOfSequence(
                f"{path.name}: {k[0]} {k[1]} seed {k[2]} D{k[3]}: incoming iteration {r['iteration']}, "
                f"expected {want}. Another process is probably writing this run; nothing was appended")
        expect[k] = want + 1


def append_rows(rows: Iterable[dict], path: Path = RESULTS_PATH) -> int:
    """Append rows (dicts of fields, as for `make_row`) to the results file. Returns rows written.

    Raises `OutOfSequence`, writing nothing, unless each run's incoming iterations are consecutive
    and continue that run's last iteration in the file (or start at 0 for a new run).
    """
    new = [make_row(**r) for r in rows]
    if not new:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        old = pq.read_table(path, schema=SCHEMA) if path.exists() else None
        _check_sequence(new, old, path)
        table = pa.Table.from_pylist(new, schema=SCHEMA)
        if old is not None:
            table = pa.concat_tables([old, table])
        _write_atomic(table, path)
    return len(new)


def run_problems(df: pd.DataFrame, total: int | None = None) -> list[str]:
    """What is wrong with one run file's rows; ``[]`` if nothing.

    Duplicated iterations, iterations that are not ``0..n-1`` in order, and — given the cell's
    ``total`` — more rows than it can have. Fewer rows than ``total`` is not a problem here: that
    is a run still going, or one to resume.
    """
    out = []
    dup = int(df.iteration.duplicated().sum())
    if dup:
        out.append(f"{dup} duplicated iterations")
    elif list(df.iteration) != list(range(len(df))):
        out.append(f"iterations are not 0..{len(df) - 1} in order")
    if total is not None and len(df) > total:
        out.append(f"{len(df)} rows, more than {total}")
    return out


def _write_atomic(table: pa.Table, path: Path) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        pq.write_table(table, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())  # on disk before it replaces anything
        os.replace(tmp, path)  # atomic
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)  # the rename itself survives a power loss
    finally:
        os.close(dfd)


def merge_runs(runs_dir: Path = RUNS_DIR, out: Path = RESULTS_PATH) -> int:
    """Concatenate every run file (sorted by name, rows in their own order) into ``out``."""
    files = sorted(Path(runs_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no run files in {runs_dir}")
    table = pa.concat_tables([pq.read_table(f, schema=SCHEMA) for f in files])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with _locked(Path(out)):
        _write_atomic(table, Path(out))
    return table.num_rows


_NULLABLE = {pa.int64(): pd.Int64Dtype(), pa.bool_(): pd.BooleanDtype()}


def read_results(path: Path = RESULTS_PATH) -> pd.DataFrame:
    """A results file — or a directory of run files, concatenated — as a DataFrame.

    Columns in contract order; integer and boolean columns keep their type with nulls
    (``Int64`` / ``boolean``) instead of silently turning into floats or objects.
    """
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    table = pa.concat_tables([pq.read_table(f, schema=SCHEMA) for f in files])
    return table.to_pandas(types_mapper=_NULLABLE.get)


def decode(series: pd.Series) -> list[np.ndarray | None]:
    """A JSON array column (``x``, ``weight_vector``, ...) back to arrays; nulls stay ``None``."""
    return [None if pd.isna(v) else np.asarray(json.loads(v), dtype=float) for v in series]
