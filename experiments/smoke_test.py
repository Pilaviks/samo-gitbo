"""Smoke test (SPEC §10): 20 random protocols evaluate in parallel and all land in a results file.

Runs the whole stack below the method on the real black box: Sobol points -> `cache.evaluate_batch`
(joblib, cache) -> `evaluate_raw` -> `results.append_rows`. Writes ``results/smoke_test.parquet``,
not ``results.parquet``, which holds experiment runs only. A second pass must be all cache hits.
"""

import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from gitbo.cache import evaluate_batch
from gitbo.results import append_rows, read_results

OUT = Path(__file__).resolve().parents[1] / "results" / "smoke_test.parquet"
PATIENT, SEED, N = "adult#001", 0, 20


def main() -> None:
    X = qmc.Sobol(d=32, scramble=True, seed=SEED).random_base2(m=5)[:N]  # first 20 of 32
    t = time.perf_counter()
    Y = evaluate_batch(X, PATIENT, SEED)
    cold = time.perf_counter() - t
    t = time.perf_counter()
    Y2 = evaluate_batch(X, PATIENT, SEED)
    warm = time.perf_counter() - t
    assert np.array_equal(Y, Y2), "cache returned different values"

    rows = [dict(method="smoke", patient=PATIENT, seed=SEED, dimension=32, iteration=i, x=x,
                 f1=f1, f2=f2, c=c, wall_clock=cold / N) for i, (x, (f1, f2, c)) in enumerate(zip(X, Y))]
    OUT.unlink(missing_ok=True)
    append_rows(rows, OUT)
    df = read_results(OUT)

    print(f"{N} protocols, {PATIENT}, seed {SEED}: cold {cold:.1f} s, warm (all hits) {warm:.2f} s")
    print(f"rows in {OUT.name}: {len(df)}; NaN in f1/f2/c: {int(df[['f1', 'f2', 'c']].isna().sum().sum())}")
    print(f"feasible {int(df.feasible.sum())}/{len(df)}; TIR {df.f1.min():.3f}-{df.f1.max():.3f}; "
          f"CV {df.f2.min():.3f}-{df.f2.max():.3f}; TBR {df.c.min():.3f}-{df.c.max():.3f}")
    print(f"scenario_id {df.scenario_id.iloc[0]}, git_sha {df.git_sha.iloc[0][:12]}")


if __name__ == "__main__":
    main()
