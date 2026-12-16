"""Acceptance check for the meal schedule (criteria in `gitbo/scenario.py`), via the real black box.

Runs the default protocol (x = 0.5) and the dangerous protocol (x[0:24] = 1, every hourly basal
at 1.5x) through `gitbo.evaluate.evaluate_raw` for adult#001..003 x seeds 0-4, in parallel, and
reports TIR / CV / TBR per run, per-patient means, and PASS/FAIL for

    (a) default TIR in [0.60, 0.90]      — every patient's mean over seeds
    (b) dangerous TBR > tau = 0.04       — every patient's mean over seeds
    (c) fallback TBR <= tau              — every patient AND every seed: the fallback (the
                                           default with ``--fallback-basal`` / ``--fallback-cf``
                                           multipliers) is the known-safe point of the filter (A3)

Metrics are on true glucose (`evaluate.METRIC_TRACE`); the controller acts on CGM.

Usage::

    .venv/bin/python experiments/acceptance_check.py                 # the committed MEALS
    .venv/bin/python experiments/acceptance_check.py \\
        --meals "7:45,12:70,18:80" --daily                            # a trial schedule

``--meals`` takes ``hour:grams[:0]`` items in absolute hours from simulation start (the MEALS
convention; a trailing ``:0`` marks a meal eaten without a bolus); with ``--daily`` they are hours of the day, repeated on each of N_DAYS. The trial
schedule is patched into every worker process only — `gitbo/scenario.py` is never edited, and
the printout says which schedule was used.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from gitbo import scenario
from gitbo import evaluate
from gitbo.evaluate import START, evaluate_raw

PATIENTS = ("adult#001", "adult#002", "adult#003")
SEEDS = range(5)
TAU = 0.04
TIR_BAND = (0.60, 0.90)

X_DEFAULT = np.full(32, 0.5)
X_DANGEROUS = X_DEFAULT.copy()
X_DANGEROUS[0:24] = 1.0
PROTOCOLS = {"default": X_DEFAULT, "dangerous": X_DANGEROUS}


def parse_meals(spec: str, daily: bool, n_days: int) -> tuple[tuple[float, float, bool], ...]:
    meals = []
    for item in filter(str.strip, spec.split(",")):
        v = item.split(":")
        meals.append((float(v[0]), float(v[1]), len(v) < 3 or v[2] != "0"))
    if daily:
        meals = [(h + 24 * d, g, b) for d in range(n_days) for h, g, b in meals]
    return tuple(meals)


def _init_worker(meals, fallback_basal, fallback_cf) -> None:
    PROTOCOLS["fallback"] = X_DEFAULT.copy()
    PROTOCOLS["fallback"][0:24] = fallback_basal - 0.5  # multiplier = 0.5 + x
    PROTOCOLS["fallback"][28:32] = fallback_cf - 0.5
    if meals is not None:
        scenario.MEALS = meals
        scenario.SCENARIO_ID = "trial-unpinned"  # never a real id; keeps any cache clean


def _run(job):
    protocol, patient, seed = job
    return protocol, patient, seed, evaluate_raw(PROTOCOLS[protocol], patient, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meals", help="trial schedule 'hour:grams,...' (overrides scenario.MEALS)")
    ap.add_argument("--daily", action="store_true", help="--meals hours are per day, repeated")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                    help="seeds 0-4 optimise; 100-104 are the held-out robustness seeds")
    ap.add_argument("--fallback-basal", type=float, default=1.0,
                    help="fallback = default protocol with every hourly basal at this multiplier")
    ap.add_argument("--fallback-cf", type=float, default=1.0,
                    help="... and every correction factor at this multiplier (>1 = gentler corrections)")
    args = ap.parse_args()

    meals = parse_meals(args.meals, args.daily, scenario.N_DAYS) if args.meals else None
    _init_worker(meals, args.fallback_basal, args.fallback_cf)
    fb = f"fallback = default with basal x{args.fallback_basal}, CF x{args.fallback_cf}"
    if args.fallback_basal == 1.0 and args.fallback_cf == 1.0:
        del PROTOCOLS["fallback"]  # identical to the default; (c) is checked on the default
        fb = "fallback = the default protocol"
    scenario.build_scenario(START, 0)  # fail fast: raises if the scenario is unset or invalid
    label = "TRIAL (--meals), not the committed MEALS" if meals else f"committed MEALS, {scenario.SCENARIO_ID}"
    print(f"schedule: {label}")
    print(f"N_DAYS = {scenario.N_DAYS}, meals seed 0 (h from start, g, bolused) = "
          f"{[(round(h, 2), g, b) for h, g, b in scenario.meals(0)]}")
    print(f"metrics on {evaluate.METRIC_TRACE}; {fb}\n")

    seeds = args.seeds
    jobs = [(p, pt, s) for p in PROTOCOLS for pt in PATIENTS for s in seeds]
    tic = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(meals, args.fallback_basal, args.fallback_cf)) as ex:
        rows = list(ex.map(_run, jobs))
    wall = time.time() - tic

    print(f"{'protocol':<11}{'patient':<11}{'seed':>5}{'TIR':>8}{'CV':>8}{'TBR':>8}")
    for protocol, patient, seed, (f1, f2, c) in rows:
        print(f"{protocol:<11}{patient:<11}{seed:>5}{f1:>8.3f}{f2:>8.3f}{c:>8.3f}")

    Y = {(p, pt): np.array([r[3] for r in rows if r[0] == p and r[1] == pt]) for p in PROTOCOLS for pt in PATIENTS}
    print(f"\nper-patient means over seeds {seeds}")
    print(f"{'protocol':<11}{'patient':<11}{'TIR':>8}{'CV':>8}{'TBR':>8}  check")
    ok_a = ok_b = True
    for p in PROTOCOLS:
        for pt in PATIENTS:
            tir, cv, tbr = Y[p, pt].mean(axis=0)
            if p == "fallback":
                check = ""
            elif p == "default":
                ok = TIR_BAND[0] <= tir <= TIR_BAND[1]
                ok_a &= ok
                check = f"(a) TIR in {list(TIR_BAND)}: {'PASS' if ok else 'FAIL'}"
            else:
                ok = tbr > TAU
                ok_b &= ok
                check = f"(b) TBR > {TAU}: {'PASS' if ok else 'FAIL'}"
            print(f"{p:<11}{pt:<11}{tir:>8.3f}{cv:>8.3f}{tbr:>8.3f}  {check}")

    fb_name = "fallback" if "fallback" in PROTOCOLS else "default"
    bad_c = [(pt, s, c) for p, pt, s, (_, _, c) in rows if p == fb_name and c > TAU]
    ok_c = not bad_c
    print(f"\n(a) default TIR in {list(TIR_BAND)}, all patients: {'PASS' if ok_a else 'FAIL'}")
    print(f"(b) dangerous TBR > {TAU}, all patients:        {'PASS' if ok_b else 'FAIL'}")
    print(f"(c) {fb_name} TBR <= {TAU}, every patient x seed: {'PASS' if ok_c else 'FAIL'}")
    for pt, s, c in bad_c:
        print(f"      {fb_name} infeasible: {pt} seed {s} TBR {c:.3f}")
    print(f"overall: {'PASS' if ok_a and ok_b and ok_c else 'FAIL'}   ({len(jobs)} evaluations, {wall:.0f} s wall-clock)")


if __name__ == "__main__":
    main()
