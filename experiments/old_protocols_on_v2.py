"""Bonus check (Amendment 3): do the best protocols found on the predictable v1 scenario stay safe
when the days vary?

For each baseline and patient, the best feasible protocol of seed 0's v1 run (max TIR, then min
CV) — the protocol a clinician would have been handed — is re-evaluated on the v2 scenario at the
optimisation seeds 0–4 and the held-out seeds 100–104. Reads the archived v1 run files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from gitbo.cache import cached_evaluate
from gitbo.results import decode, read_results
from gitbo.scenario import SCENARIO_ID

REPO = Path(__file__).resolve().parents[1]
V1 = REPO / "results" / "archive" / "3day-3meal-lunchomit-bg-v1" / "runs"
OUT = REPO / "results" / "old_protocols_on_v2.csv"
SEEDS = list(range(5)) + list(range(100, 105))


def main() -> None:
    df = read_results(V1)
    df = df[(df.seed == 0) & df.feasible & (df.method != "sobol")]
    best = (df.sort_values(["f1", "f2"], ascending=[False, True])
              .groupby(["method", "patient"]).head(1).reset_index(drop=True))
    best["x_arr"] = decode(best.x)
    jobs = [(r.method, r.patient, s, r.x_arr) for r in best.itertuples() for s in SEEDS]
    Y = Parallel(n_jobs=-1)(delayed(cached_evaluate)(x, p, s, scenario_id=SCENARIO_ID) for _, p, s, x in jobs)
    out = pd.DataFrame([dict(method=m, patient=p, seed=s, held_out=s >= 100, f1=y[0], f2=y[1], c=y[2])
                        for (m, p, s, _), y in zip(jobs, Y)])
    out["unsafe"] = out.c > 0.04
    out.to_csv(OUT, index=False)
    v1 = best.set_index(["method", "patient"])[["f1", "f2", "c"]].round(3)
    print("on v1 (seed 0, where they were found):\n", v1.to_string())
    print("\non v2:\n", out.groupby(["method", "patient", "held_out"])
          .agg(tir=("f1", "mean"), tbr_mean=("c", "mean"), tbr_max=("c", "max"),
               unsafe_runs=("unsafe", "sum"), runs=("unsafe", "size")).round(3).to_string())


if __name__ == "__main__":
    main()
