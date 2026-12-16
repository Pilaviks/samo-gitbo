"""One-off repair: the double-launch incident of 12-13 Oct 2026.

Two E2 launchers ran at once. Nine sobol cells (adult#001 seeds 0, 1, 3, 4; adult#002 seeds 0-4)
were written by two processes from iteration 20 on, so each of iterations 20..119 is in the file
twice: same x, same (f1, f2, c) up to floating-point noise (largest seen: 2e-15). This keeps the
first copy of every iteration, after asserting that the two copies agree.

Steps, per file: back it up to ``results/archive/dup-incident-2026-10-13/`` (never overwriting a
backup), assert both copies of every iteration have identical ``x`` and ``f1``/``f2``/``c`` within
1e-12, keep the first copy, assert the result is exactly iterations 0..119 in order with 120 rows,
and write it back atomically (`results._write_atomic`). Re-running is safe: a file that is already
clean is reported and left alone.

One exception, decided on 13 Oct: sobol adult#002 seed 3, iteration 25. Its two copies
differ in f2 by 1.1e-7 (f1 and c identical), so the 1e-12 assert refused the file. Two fresh
``evaluate_raw`` calls and the cache entry all reproduce the *second* copy exactly, so that one
iteration keeps the second copy. It is asserted, not trusted: same x, f1 and c exact, f2 within
1e-6, and the kept copy equal to the cache bit for bit. Every other pair stays at 1e-12.

    .venv/bin/python scripts/dedup_incident_2026_10_13.py
"""

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from gitbo.cache import lookup
from gitbo.results import RUNS_DIR, SCHEMA, _locked, _write_atomic, decode, read_results, run_path

REPO = Path(__file__).resolve().parents[1]
BACKUP = REPO / "results" / "archive" / "dup-incident-2026-10-13"
AFFECTED = [("adult#001", s) for s in (0, 1, 3, 4)] + [("adult#002", s) for s in range(5)]
TOTAL, ATOL = 120, 1e-12
KEEP_SECOND = {("adult#002", 3): 25}  # (patient, seed) -> iteration; see the docstring
ATOL_EXCEPTION = 1e-6


def _check_exception(df, path: Path, patient: str, seed: int, it: int) -> None:
    g = df[df.iteration == it]
    assert len(g) == 2 and g.x.iloc[0] == g.x.iloc[1], f"{path.name}: iteration {it}: not a same-x pair"
    a, b = g[["f1", "f2", "c"]].to_numpy(dtype=float)
    assert a[0] == b[0] and a[2] == b[2], f"{path.name}: iteration {it}: f1 or c differ"
    assert abs(a[1] - b[1]) <= ATOL_EXCEPTION, f"{path.name}: iteration {it}: f2 differs by {abs(a[1] - b[1])}"
    cached = lookup(decode(g.x.iloc[[1]])[0], patient, seed)
    assert cached is not None and tuple(b) == tuple(cached), f"{path.name}: iteration {it}: {b} != cache {cached}"


def dedup(path: Path, patient: str, seed: int) -> tuple[int, int]:
    """Deduplicate one run file in place. Returns (rows before, rows after)."""
    exception = KEEP_SECOND.get((patient, seed))
    with _locked(path):
        df = read_results(path)
        before = len(df)
        if before == TOTAL and list(df.iteration) == list(range(TOTAL)):
            return before, before  # already clean
        backup = BACKUP / path.name
        if not backup.exists():
            shutil.copy2(path, backup)

        for it, g in df.groupby("iteration"):
            assert len(g) in (1, 2), f"{path.name}: iteration {it} appears {len(g)} times"
            if len(g) == 2 and it != exception:
                assert g.x.iloc[0] == g.x.iloc[1], f"{path.name}: iteration {it}: x differs"
                a, b = g[["f1", "f2", "c"]].to_numpy(dtype=float)
                assert np.allclose(a, b, rtol=0, atol=ATOL), f"{path.name}: iteration {it}: {a} vs {b}"

        keep = ~df.duplicated("iteration", keep="first")
        if exception is not None:
            _check_exception(df, path, patient, seed, exception)
            first, second = df.index[df.iteration == exception]
            keep[first], keep[second] = False, True
        # Kept rows in iteration order (a kept second copy sits after its block's first copies).
        order = df[keep].sort_values("iteration", kind="stable").index.to_numpy()
        assert len(order) == TOTAL, f"{path.name}: {len(order)} rows after dedup"
        assert list(df.iteration[order]) == list(range(TOTAL)), f"{path.name}: iterations not 0..{TOTAL - 1}"

        # Take from the Arrow table itself, not the DataFrame, so the kept rows are written back
        # byte-for-byte as they were read: same types, same timestamps, same JSON text.
        table = pq.read_table(path, schema=SCHEMA).take(pa.array(order))
        _write_atomic(table, path)
    return before, table.num_rows


def main() -> None:
    BACKUP.mkdir(parents=True, exist_ok=True)
    failed = []
    for patient, seed in AFFECTED:  # files are independent: one refusal does not stop the rest
        path = run_path("sobol", patient, seed, 32, RUNS_DIR)
        try:
            before, after = dedup(path, patient, seed)
        except AssertionError as e:
            print(f"{path.name}: REFUSED, file left untouched: {e}")
            failed.append(path.name)
            continue
        print(f"{path.name}: {before} -> {after} rows" + ("" if before != after else " (already clean)"))
    if failed:
        raise SystemExit(f"refused: {failed}")


if __name__ == "__main__":
    main()
