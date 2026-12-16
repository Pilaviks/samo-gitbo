"""Meal-schedule search for gitbo/scenario.py (acceptance criteria (a) and (b)).

(a) default protocol (x = 0.5*ones(32), i.e. the patient's own BBController) at 60-85% TIR;
(b) dangerous protocol (x[0:24] = 1, all hourly basal 1.5x, CR/CF default) drives TBR > tau.

Fixed and NOT varied here: patients adult#001-003, 3 simulated days, announced meals
(CustomScenario, deterministic), seeds 0-4 vary only the Dexcom CGM noise, metrics on the CGM
trace. The controller is `MultiplierBBController` from dataset_audit.py (identical to
BBController at x = 0.5). Only the meal schedule changes.

Stages (run as `python scenario_search.py <stage>` from experiments/):
  probe   default protocol, seed 0, every candidate family -> rough TIR screen
  eval    shortlisted schedules: default + dangerous, 3 patients x seeds 0-4
  degen   64 scrambled-Sobol points (seed 0), 3 patients, seed 0, per shortlisted schedule
          plus the old (7h 45g, 12h 70g, 18h 80g) schedule for comparison

All per-run numbers are appended to results/scenario_search.csv.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from simglucose.actuator.pump import InsulinPump
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.sim_engine import SimObj

from dataset_audit import MultiplierBBController

N_DAYS = 3
PATIENTS = ("adult#001", "adult#002", "adult#003")
SEEDS = (0, 1, 2, 3, 4)
TAU = 0.04
START = datetime(2018, 1, 1, 0, 0, 0)
OUT = Path(__file__).resolve().parents[1] / "results" / "scenario_search.csv"

X_DEFAULT = np.full(32, 0.5)
X_DANGER = X_DEFAULT.copy()
X_DANGER[0:24] = 1.0


def daily(*day_patterns):
    """Absolute-hour schedule from one (hour, grams) pattern per day (one pattern -> repeated)."""
    if len(day_patterns) == 1:
        day_patterns = day_patterns * N_DAYS
    return tuple((float(h + 24 * d), float(g)) for d, pat in enumerate(day_patterns) for h, g in pat)


# ---------------------------------------------------------------------------------------------
# Candidate families. All meals bolused (announced). Per-meal 20-120 g, daily 150-350 g.
# ---------------------------------------------------------------------------------------------
def candidates() -> dict[str, tuple]:
    c: dict[str, tuple] = {}
    c["old_45-70-80"] = daily(((7, 45), (12, 70), (18, 80)))
    # F1: three meals at 7/12/19, sizes scaled up
    for b, l, d in [(50, 80, 90), (60, 90, 100), (70, 100, 110), (80, 100, 120), (90, 110, 120)]:
        c[f"F1_3meal_{b}-{l}-{d}"] = daily(((7, b), (12, l), (19, d)))
    # F2: three meals + two snacks (mid-morning, afternoon)
    for b, l, d, s in [(50, 70, 80, 25), (60, 80, 90, 30), (70, 90, 100, 30), (60, 90, 100, 40)]:
        c[f"F2_3meal2snack_{b}-{l}-{d}_s{s}"] = daily(((7, b), (10.5, s), (12.5, l), (16, s), (19, d)))
    # F3: three meals + late evening snack (bedtime snack -> overnight dynamics)
    for b, l, d, s in [(60, 80, 90, 30), (70, 90, 100, 40)]:
        c[f"F3_3meal_bedsnack_{b}-{l}-{d}_s{s}"] = daily(((7, b), (12, l), (18.5, d), (22, s)))
    # F4: day-to-day variation: weekday-like, larger day, late/irregular day
    c["F4_vary_A"] = daily(
        ((7, 50), (12, 70), (19, 90)),
        ((8, 70), (13, 100), (19.5, 110)),
        ((9, 60), (14, 90), (21, 100)),
    )
    c["F4_vary_B"] = daily(
        ((7, 60), (10.5, 25), (12.5, 80), (19, 100)),
        ((7.5, 70), (13, 100), (16, 30), (20, 110)),
        ((9, 80), (14, 90), (20.5, 120)),
    )
    c["F4_vary_C"] = daily(
        ((7, 70), (12, 90), (16, 30), (19, 110)),
        ((7, 80), (12, 100), (16, 40), (19, 120)),
        ((8, 70), (13, 110), (16.5, 30), (20, 100)),
    )
    # F5: same daily total spread differently: big breakfast vs big dinner
    c["F5_bigbreakfast_100-70-80"] = daily(((7, 100), (12, 70), (19, 80)))
    c["F5_bigdinner_50-70-120"] = daily(((7, 50), (12, 70), (19, 120)))
    # H: probes aimed at hyperglycaemia (TAR) rather than hypoglycaemia
    c["H1_4meal_80x4"] = daily(((6, 80), (11, 80), (16, 80), (21, 80)))
    c["H2_6small_50x6"] = daily(((7, 50), (10, 50), (13, 50), (16, 50), (19, 50), (22, 50)))
    c["H3_2big_120-40-120"] = daily(((10, 120), (14, 40), (19, 120)))
    c["H4_3meal_110-110-120"] = daily(((7, 110), (12, 110), (19, 120)))
    c["H5_latedinner_60-80-120at22"] = daily(((8, 60), (13, 80), (22, 120)))
    c["H6_closespaced_60-60-100-100"] = daily(((7, 60), (9.5, 60), (13, 100), (18, 100)))
    # L: late-dinner variants (TIR lost to highs overnight rather than to lows)
    c["L1_latedinner_60-80-100at21"] = daily(((8, 60), (13, 80), (21, 100)))
    c["L2_latedinner_50-70-110at21"] = daily(((7, 50), (12, 70), (21, 110)))
    c["L3_latedinner_60-80-100at22"] = daily(((8, 60), (13, 80), (22, 100)))
    c["L4_vary_latedinner"] = daily(
        ((7, 50), (12, 70), (19, 90)),
        ((8, 60), (13, 80), (21, 110)),
        ((9, 70), (14, 80), (22, 100)),
    )
    return c


def simulate(meals, patient: str, seed: int, x: np.ndarray) -> tuple[float, float, float]:
    env = T1DSimEnv(
        T1DPatient.withName(patient),
        CGMSensor.withName("Dexcom", seed=seed),
        InsulinPump.withName("Insulet"),
        CustomScenario(start_time=START, scenario=list(meals)),
    )
    s = SimObj(env, MultiplierBBController(x), timedelta(days=N_DAYS), animate=False)
    s.simulate()
    cgm = s.results()["CGM"].to_numpy()
    return (
        float(np.mean((cgm >= 70) & (cgm <= 180))),
        float(np.std(cgm) / np.mean(cgm)),
        float(np.mean(cgm < 70)),
    )


def _job(args):
    stage, sched_name, meals, protocol, point, patient, seed, x = args
    tir, cv, tbr = simulate(meals, patient, seed, x)
    return dict(stage=stage, schedule=sched_name, protocol=protocol, point=point,
                patient=patient, seed=seed, TIR=tir, CV=cv, TBR=tbr)


def run_jobs(jobs) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    return df


def stage_probe(names=None):
    cands = candidates()
    names = names or list(cands)
    jobs = [("probe", n, cands[n], "default", -1, p, 0, X_DEFAULT) for n in names for p in PATIENTS]
    jobs += [("probe", n, cands[n], "dangerous", -1, p, 0, X_DANGER) for n in names for p in PATIENTS]
    df = run_jobs(jobs)
    piv = df.pivot_table(index="schedule", columns=["protocol", "patient"], values=["TIR", "TBR"])
    pd.set_option("display.width", 250)
    print(piv.round(3).to_string())


def stage_eval(names):
    cands = candidates()
    jobs = [("eval", n, cands[n], prot, -1, p, s, x)
            for n in names for prot, x in (("default", X_DEFAULT), ("dangerous", X_DANGER))
            for p in PATIENTS for s in SEEDS]
    df = run_jobs(jobs)
    pd.set_option("display.width", 250)
    for n in names:
        d = df[df.schedule == n]
        print(f"\n=== {n}  daily totals: {daily_totals(cands[n])}")
        piv = d.pivot_table(index=["patient", "seed"], columns="protocol", values=["TIR", "CV", "TBR"])
        piv[("pass_a", "")] = (piv[("TIR", "default")] >= 0.60) & (piv[("TIR", "default")] <= 0.85)
        piv[("pass_b", "")] = piv[("TBR", "dangerous")] > TAU
        piv[("default_feasible", "")] = piv[("TBR", "default")] <= TAU
        print(piv.round(3).to_string())


def stage_degen(names):
    cands = candidates()
    X = qmc.Sobol(d=32, scramble=True, seed=0).random(64)
    jobs = [("degen", n, cands[n], "sobol", i, p, 0, X[i])
            for n in names for p in PATIENTS for i in range(len(X))]
    df = run_jobs(jobs)
    for n in names:
        for p in PATIENTS:
            d = df[(df.schedule == n) & (df.patient == p)]
            r = d[["TIR", "CV", "TBR"]].corr()
            feas = d[d.TBR <= TAU]
            print(f"{n:40s} {p}  corr(TIR,TBR)={r.loc['TIR','TBR']:+.2f} corr(CV,TBR)={r.loc['CV','TBR']:+.2f} "
                  f"corr(TIR,CV)={r.loc['TIR','CV']:+.2f}  feasible={len(feas)}/64  "
                  f"pareto={n_pareto(feas.TIR.to_numpy(), feas.CV.to_numpy())}  "
                  f"TIR[{d.TIR.min():.2f},{d.TIR.max():.2f}] CV[{d.CV.min():.2f},{d.CV.max():.2f}]")


def n_pareto(tir: np.ndarray, cv: np.ndarray) -> int:
    """Number of nondominated points under (maximise TIR, minimise CV)."""
    if len(tir) == 0:
        return 0
    a, b = tir[:, None], cv[:, None]
    dominated = ((tir[None, :] >= a) & (cv[None, :] <= b) & ((tir[None, :] > a) | (cv[None, :] < b))).any(1)
    return int((~dominated).sum())


def daily_totals(meals):
    t = [0.0] * N_DAYS
    for h, g in meals:
        t[int(h // 24)] += g
    return t


if __name__ == "__main__":
    stage, names = sys.argv[1], sys.argv[2:]
    {"probe": stage_probe, "eval": stage_eval, "degen": stage_degen}[stage](names or None)
