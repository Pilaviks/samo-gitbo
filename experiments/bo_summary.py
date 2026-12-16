"""E2 BO results as mean ± std over seeds (added 5 Nov 2026), plus total runtime.

Final hypervolume (feasible points, per-patient reference point = decision 7, from the default
protocol's objectives averaged over seeds 0-4) and unsafe evaluations after the 20-point initial
design (c > 0.04). Same definitions as experiments/stats_wilcoxon.py.

Usage: python bo_summary.py <results.parquet> <cache_dir> <out_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TAU, N_INIT = 0.04, 20
SCEN, SIMV = "3day-3meal-varied-lunchomit-bg-v2", "a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc"
PATIENTS = ["adult#001", "adult#002", "adult#003"]
ORDER = ["samo-gitbo-s1", "gitbo-scalarized-s1", "samo-gitbo-ab2-nofilter-s1", "samo-gitbo-v1-perobj-s1",
         "samo-gitbo-ab1-gp-s1", "samo-gitbo", "gitbo-scalarized", "samo-gitbo-ab2-nofilter",
         "samo-gitbo-v1-perobj", "samo-gitbo-ab1-gp", "qnehvi", "qparego", "sobol"]


def ref_point(cache_dir, patient):
    xs = ",".join(f"{v:.6f}" for v in np.full(32, 0.5))
    Y = []
    for s in range(5):
        k = hashlib.sha256(json.dumps([xs, patient, s, SCEN, SIMV]).encode()).hexdigest()
        e = json.loads((Path(cache_dir) / k[:2] / f"{k}.json").read_text())
        Y.append([e["f1"], e["f2"]] if "f1" in e else e["y"][:2])
    f1, f2 = np.mean(Y, axis=0)
    return np.array([f1 * 0.9, -f2 * 1.1])


def hv(F, r):
    F = F[np.all(F > r, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.lexsort((-F[:, 1], -F[:, 0]))]
    best = np.concatenate([[r[1]], np.maximum.accumulate(F[:, 1])[:-1]])
    F = F[F[:, 1] > best]
    return float(np.sum((F[:, 0] - np.append(F[1:, 0], r[0])) * (F[:, 1] - r[1])))


def main(path, cache_dir, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(path)
    e2 = d[d.patient.isin(PATIENTS)]
    refs = {p: ref_point(cache_dir, p) for p in PATIENTS}
    rows = []
    for (m, p, s), g in e2.groupby(["method", "patient", "seed"]):
        g = g.sort_values("iteration")
        F = np.column_stack([g.f1, -g.f2])[g.c.to_numpy() <= TAU]
        rows.append({"method": m, "patient": p, "seed": s, "hv": hv(F, refs[p]),
                     "unsafe": int((g[g.iteration >= N_INIT].c > TAU).sum()),
                     "iterations": len(g), "wall_clock_s": g.wall_clock.sum()})
    runs = pd.DataFrame(rows); runs.to_csv(out / "e2_per_run.csv", index=False)

    def ms(x, k=4):
        return f"{x.mean():.{k}f} ± {x.std(ddof=1):.{k}f}" if len(x) > 1 else f"{x.mean():.{k}f}"

    tab = []
    for m in ORDER:
        r = runs[runs.method == m]
        row = {"method": m, "runs": len(r), "HV (all)": ms(r.hv), "Unsafe (all)": ms(r.unsafe, 1)}
        for p in PATIENTS:
            q = r[r.patient == p]
            row[f"HV {p}"] = ms(q.hv); row[f"Unsafe {p}"] = ms(q.unsafe, 1)
        tab.append(row)
    tab = pd.DataFrame(tab); tab.to_csv(out / "table_bo_mean_std.csv", index=False)
    pd.DataFrame([{"patient": p, "ref_TIR": r[0], "ref_negCV": r[1]} for p, r in refs.items()]) \
        .to_csv(out / "reference_points.csv", index=False)

    # runtime of the full experiments, from the per-evaluation wall clock in the results file
    rt = d.assign(exp=np.where(d.patient.isin(PATIENTS), "E2", "E1")).groupby("exp").wall_clock.agg(["sum", "count"])
    rt["hours"] = rt["sum"] / 3600
    rt.to_csv(out / "runtime.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(tab[["method", "runs", "HV (all)", "Unsafe (all)"]].to_string(index=False)); print(rt)


if __name__ == "__main__":
    main(*sys.argv[1:4])
