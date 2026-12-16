"""Robustness of the final protocols on the held-out seeds 100–104 (SPEC §8, Amendment 3).

For every E2 run (method × patient × seed 0–4), the protocol a clinician would be handed is the
run's best feasible point: maximum TIR among its evaluations with ``c <= 0.04``, ties broken by
the lower CV. Each of these protocols, plus the plain default (``x = 0.5``) and the CF 1.5x
fallback for each patient, is re-evaluated on the held-out seeds 100–104. Those seeds use
different meal realisations, a different day with the lunch bolus, and different CGM noise.

Report, per method and patient and pooled: TIR / CV / TBR, mean ± sd over (5 runs × 5 held-out
seeds); how many of those evaluations have TBR > 0.04; and the in-sample TIR / TBR that the same
protocols had on the seed where they were found, for the optimism gap.

Evaluations go through the cache (`cache.cached_evaluate`), so a rerun after new run files land
only simulates the new protocols. Run it on the machine where the cache lives.

    .venv/bin/python experiments/robustness_heldout.py --dry-run
    .venv/bin/python experiments/robustness_heldout.py --n-jobs 9

Outputs in ``results/analysis/``: ``robustness_protocols.csv`` (one row per protocol, with x),
``robustness_evals.csv`` (one row per held-out evaluation), ``robustness_summary.csv``,
``robustness.md``.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis_common import OUT_DIR, TAU, load_runs, mean_sd, to_markdown, write_md
from gitbo.cache import cached_evaluate, lookup
from gitbo.results import decode
from gitbo.safety import fallback_protocol
from gitbo.scenario import SCENARIO_ID

HELD_OUT = list(range(100, 105))
FULL_RUN = 120


def best_protocols(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run: its best feasible point (max f1, then min f2), with the in-sample values."""
    rows = []
    for (m, p, s), g in df.groupby(["method", "patient", "seed"]):
        feas = g[g.c <= TAU]
        if feas.empty:
            print(f"warning: {m} {p} seed {s} has no feasible point; skipped")
            continue
        if len(g) < FULL_RUN:
            print(f"warning: {m} {p} seed {s} has {len(g)} of {FULL_RUN} evaluations (run unfinished?)")
        b = feas.sort_values(["f1", "f2", "iteration"], ascending=[False, True, True]).iloc[0]
        rows.append(dict(method=m, patient=p, seed=int(s), iteration=int(b.iteration), n_evals=len(g),
                         f1_in=b.f1, f2_in=b.f2, c_in=b.c, x=decode(pd.Series([b.x]))[0]))
    return pd.DataFrame(rows)


def references(patients: list[str]) -> pd.DataFrame:
    """The plain default and the fallback, per patient (no in-sample value: not found by search)."""
    out = []
    for p in patients:
        out.append(dict(method="default", patient=p, seed=-1, x=np.full(32, 0.5)))
        out.append(dict(method="fallback", patient=p, seed=-1, x=fallback_protocol(32)))
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", nargs="*", help="only these methods (default: every E2 method)")
    ap.add_argument("--n-jobs", type=int, default=-2)
    ap.add_argument("--dry-run", action="store_true", help="count evaluations and cache hits, simulate nothing")
    args = ap.parse_args()

    df = load_runs()
    df = df[df.experiment == "E2"]
    if args.methods:
        df = df[df.method.isin(args.methods)]
    bad = set(df.scenario_id.unique()) - {SCENARIO_ID}
    if bad:
        raise SystemExit(f"run files from another scenario {bad}; this process runs {SCENARIO_ID}")
    protos = pd.concat([best_protocols(df), references(sorted(df.patient.unique()))], ignore_index=True)

    jobs = [(i, r.patient, s) for i, r in protos.iterrows() for s in HELD_OUT]
    missing = [j for j in jobs if lookup(protos.x[j[0]], j[1], j[2]) is None]
    print(f"{len(protos)} protocols × {len(HELD_OUT)} held-out seeds = {len(jobs)} evaluations; "
          f"{len(jobs) - len(missing)} cached, {len(missing)} to simulate")
    if args.dry_run:
        print(protos.groupby("method").size().to_string())
        return

    t = time.perf_counter()
    Y = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(cached_evaluate)(protos.x[i], p, s, scenario_id=SCENARIO_ID) for i, p, s in jobs)
    print(f"done in {time.perf_counter() - t:.0f} s")

    ev = pd.DataFrame([dict(method=protos.method[i], patient=p, found_seed=protos.seed[i],
                            heldout_seed=s, f1=y[0], f2=y[1], c=y[2]) for (i, p, s), y in zip(jobs, Y)])
    ev["unsafe"] = ev.c > TAU

    def summarise(g: pd.DataFrame, pr: pd.DataFrame) -> dict:
        return dict(protocols=len(pr), evals=len(g),
                    tir=mean_sd(g.f1), cv=mean_sd(g.f2), tbr=mean_sd(g.c), tbr_max=g.c.max(),
                    unsafe=f"{int(g.unsafe.sum())} / {len(g)}",
                    runs_ever_unsafe=f"{int(g.groupby(['patient', 'found_seed']).unsafe.any().sum())} / {len(pr)}",
                    tir_in_sample=mean_sd(pr.f1_in) if "f1_in" in pr and pr.f1_in.notna().any() else "–",
                    tbr_in_sample=mean_sd(pr.c_in) if "c_in" in pr and pr.c_in.notna().any() else "–")

    rows = []
    order = ["default", "fallback"] + sorted(m for m in ev.method.unique() if m not in ("default", "fallback"))
    for m in order:
        for p in sorted(ev.patient.unique()) + ["all"]:
            g = ev[(ev.method == m) & ((ev.patient == p) | (p == "all"))]
            pr = protos[(protos.method == m) & ((protos.patient == p) | (p == "all"))]
            rows.append(dict(method=m, patient=p, **summarise(g, pr)))
    summary = pd.DataFrame(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(protos.assign(x=[json.dumps(np.round(x, 6).tolist()) for x in protos.x])).to_csv(
        OUT_DIR / "robustness_protocols.csv", index=False)
    ev.to_csv(OUT_DIR / "robustness_evals.csv", index=False)
    summary.to_csv(OUT_DIR / "robustness_summary.csv", index=False)
    pooled = summary[summary.patient == "all"].drop(columns="patient")
    notes = ("Per run (method × patient × seed 0–4), the best feasible protocol (max TIR with "
             "TBR <= 0.04, ties to lower CV) is re-evaluated on held-out seeds 100–104; default and "
             "fallback likewise, per patient. Metric columns: mean ± sd over all held-out evaluations "
             "in the cell. `unsafe`: held-out evaluations with TBR > 0.04. `runs_ever_unsafe`: protocols "
             "that break the constraint on at least one held-out seed. `*_in_sample`: the same protocols "
             "on the seed where they were found (always feasible there, by selection).")
    write_md(OUT_DIR / "robustness.md", "Held-out robustness of the final protocols (seeds 100–104)",
             [("Pooled over patients", to_markdown(pooled)),
              ("Per patient", to_markdown(summary[summary.patient != "all"]))], notes)
    print(to_markdown(pooled))
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
