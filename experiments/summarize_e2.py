"""Summary table of the E2 runs: final hypervolume and safety, per method and patient.

Reads ``results/runs/`` only (via `merge_runs`, which rebuilds ``results/results.parquet``).
Hypervolume: feasible points only, per patient's fixed reference point (decision 7).
Mean +- standard error over seeds.
"""

import numpy as np
import pandas as pd

from gitbo.hypervolume import hypervolume_trace
from gitbo.problem import default_reference_point
from gitbo.results import RESULTS_PATH, merge_runs, read_results

N_INITIAL = 20


def main() -> None:
    n = merge_runs()
    df = read_results(RESULTS_PATH)
    df = df[df.dimension == 32]  # E2 only: E1 rows (c2dtlz2, c2dtlz2s) have no simglucose reference point
    print(f"{n} rows merged into {RESULTS_PATH.name}; methods {sorted(df.method.unique())}\n")
    refs = {p: default_reference_point(p) for p in sorted(df.patient.unique())}

    rows = []
    for (m, p, s), g in df.groupby(["method", "patient", "seed"]):
        g = g.sort_values("iteration")
        hv = hypervolume_trace(g.f1.to_numpy(), g.f2.to_numpy(), g.c.to_numpy(), refs[p])
        assert np.all(np.diff(hv) >= 0), f"HV dips in {m} {p} {s}"  # figure check 1
        after = g[g.iteration >= N_INITIAL]
        feas = g[g.feasible]
        rows.append(dict(method=m, patient=p, seed=s, hv=hv[-1], hv_at_init=hv[N_INITIAL - 1],
                         unsafe=int((~g.feasible).sum()), unsafe_bo=int((~after.feasible).sum()),
                         best_tir=feas.f1.max(), best_cv=feas.f2.min()))
    r = pd.DataFrame(rows)

    def mse(x):
        return f"{x.mean():.4f} ± {x.std(ddof=1) / np.sqrt(len(x)):.4f}"

    print("Final hypervolume (mean ± s.e. over 5 seeds)")
    print(r.pivot_table(index="patient", columns="method", values="hv", aggfunc=mse).to_string(), "\n")
    print("Unsafe evaluations after the initial design (of 100), mean over seeds")
    print(r.pivot_table(index="patient", columns="method", values="unsafe_bo", aggfunc="mean").round(1).to_string(), "\n")
    print("Best feasible TIR found, mean over seeds")
    print(r.pivot_table(index="patient", columns="method", values="best_tir", aggfunc="mean").round(3).to_string(), "\n")
    rank = r.groupby(["patient", "seed"]).hv.rank(ascending=False)
    print("Mean HV rank (1 = best) over patients x seeds:")
    print(r.assign(rank=rank).groupby("method")["rank"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
