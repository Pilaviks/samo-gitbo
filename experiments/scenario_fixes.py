"""Scenario-fix experiments: carb-counting error and unannounced snacks (experiment-only).

Nothing under gitbo/ is edited. The real controller (`gitbo.controller.ProtocolController`) and
encoding (`gitbo.encoding.encode`) are used; a thin subclass rescales the meal the controller
*sees* (``info["meal"]``) by a fixed per-meal factor:

    factor = 1.0   announced, counted exactly (the current gitbo setting)
    factor = 0.8   announced, carbohydrate under-estimated by 20 %
    factor = 0.0   unannounced (no meal bolus, hence also no correction at that step)

The patient always eats the full grams. Everything is deterministic given (x, patient, seed); the
seed enters only through the Dexcom CGM noise (and, through it, the CGM-triggered correction).

Metrics are computed on three traces of the same run:
    cgm     env.CGM_hist          (what gitbo.evaluate uses today)
    bg      env.BG_hist           (noise-free subcutaneous glucose Gsub = x[12]/Vg)
    plasma  x[3]/Vg after each step (noise-free plasma glucose)

Stages (``.venv/bin/python experiments/scenario_fixes.py <stage>``):
    check    factors = 1 reproduces gitbo.evaluate.evaluate_raw exactly (CGM)
    verify   previous agent's schedules, default + dangerous, 3 patients x seeds 0-4
    probe    candidate fixes, default + dangerous, seed 0
    eval     shortlisted fixes, default + dangerous, 3 patients x seeds 0-4
    degen    64 scrambled-Sobol points (seed 0), 3 patients, sensor seed 0
    summary  print the tables from results/scenario_fixes.csv

Rows are appended to results/scenario_fixes.csv (one row per run, all metric variants).
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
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

from gitbo import scenario as gscen
from gitbo.controller import ProtocolController
from gitbo.encoding import encode

PATIENTS = ("adult#001", "adult#002", "adult#003")
SEEDS = (0, 1, 2, 3, 4)
TAU = 0.04
N_DAYS = gscen.N_DAYS
START = gscen.START
OUT = Path(__file__).resolve().parents[1] / "results" / "scenario_fixes.csv"

X_DEFAULT = np.full(32, 0.5)
X_DANGER = X_DEFAULT.copy()
X_DANGER[0:24] = 1.0


def daily(pattern):
    """(hour_of_day, grams, factor) per day -> absolute-hour list, repeated over N_DAYS."""
    return tuple((float(h + 24 * d), float(g), float(f)) for d in range(N_DAYS) for h, g, f in pattern)


# Schedules: (hour_of_day, grams, controller-seen fraction of the grams)
BASE_OLD = ((7, 45, 1), (12, 70, 1), (18, 80, 1))
BASE_BEST = ((8, 60, 1), (13, 80, 1), (22, 100, 1))  # previous agent's best
BASE_F1 = ((7, 60, 1), (12, 90, 1), (19, 100, 1))
BASE = ((7, 50, 1), (12, 70, 1), (19, 80, 1))  # 200 g/day, an ordinary adult day


def with_factor(pattern, f):
    return tuple((h, g, f) for h, g, _ in pattern)


SCHEDULES = {
    # verification of the previous agent's claims (all exact, announced)
    "V_old_45-70-80": daily(BASE_OLD),
    "V_best_8h60-13h80-22h100": daily(BASE_BEST),
    "V_F1_60-90-100": daily(BASE_F1),
    # candidate fixes on BASE (7h 50 g, 12h 70 g, 19h 80 g)
    "base_exact": daily(BASE),
    "A20_under20": daily(with_factor(BASE, 0.8)),
    "A30_under30": daily(with_factor(BASE, 0.7)),
    "B30_snack30_16h": daily(BASE + ((16, 30, 0),)),
    "B40_snack40_16h": daily(BASE + ((16, 40, 0),)),
    "B30x2_snacks30_10h_16h": daily(BASE + ((10, 30, 0), (16, 30, 0))),
    "C_under20_snack30": daily(with_factor(BASE, 0.8) + ((16, 30, 0),)),
    "A20_on_old": daily(with_factor(BASE_OLD, 0.8)),
    "A30_on_old": daily(with_factor(BASE_OLD, 0.7)),
    # probe2: stronger fixes
    "C30_under30_snack30": daily(with_factor(BASE, 0.7) + ((16, 30, 0),)),
    "A30_on_F1": daily(with_factor(BASE_F1, 0.7)),
    "C30_F1_snack30": daily(with_factor(BASE_F1, 0.7) + ((16, 30, 0),)),
    "M_missed_lunch_d2": tuple((h, g, 0.0 if h == 36.0 else f) for h, g, f in daily(BASE)),
    "M_missed_lunch_daily": daily(((7, 50, 1), (12, 70, 0), (19, 80, 1))),
    "M_missed_dinner_daily": daily(((7, 50, 1), (12, 70, 1), (19, 80, 0))),
    "B60_snack60_16h": daily(BASE + ((16, 60, 0),)),
    "M_missed_lunch_d2d3": tuple((h, g, 0.0 if h in (36.0, 60.0) else f) for h, g, f in daily(BASE)),
}


class CarbErrorController(ProtocolController):
    """ProtocolController that boluses for ``factor * grams`` of each meal (factor fixed per meal)."""

    def __init__(self, params, meal_factors: dict[int, float]):
        super().__init__(params)
        self.meal_factors = meal_factors  # minute from START -> factor

    def policy(self, observation, reward, done, **info):
        meal = info.get("meal")
        if meal and meal > 0:
            dt = info.get("sample_time", 1)
            m_end = (info["time"] - START).total_seconds() / 60.0
            fac = [f for m, f in self.meal_factors.items() if m_end - dt <= m < m_end]
            if len(fac) != 1:
                raise RuntimeError(f"meal step at minute {m_end} matched {len(fac)} meals")
            info["meal"] = meal * fac[0]
        return super().policy(observation, reward, done, **info)


class PlasmaEnv(T1DSimEnv):
    """T1DSimEnv that also records noise-free plasma glucose x[3]/Vg after every step."""

    def _reset(self):
        super()._reset()
        self.plasma_hist = [self.patient.state[3] / self.patient._params.Vg]

    def step(self, action, **kw):
        out = super().step(action, **kw)
        self.plasma_hist.append(self.patient.state[3] / self.patient._params.Vg)
        return out


def simulate(x, patient, seed, meals):
    env = PlasmaEnv(
        T1DPatient.withName(patient),
        CGMSensor.withName(gscen.SENSOR, seed=int(seed)),
        InsulinPump.withName(gscen.PUMP),
        CustomScenario(start_time=START, scenario=[(h, g) for h, g, _ in meals]),
    )
    factors = {round(h * 60): f for h, _, f in meals}
    SimObj(env, CarbErrorController(encode(x, patient), factors), timedelta(days=N_DAYS),
           animate=False).simulate()
    return env


def metrics(trace):
    g = np.asarray(trace, dtype=float)
    return dict(TIR=float(np.mean((g >= 70) & (g <= 180))), CV=float(np.std(g) / np.mean(g)),
                TBR=float(np.mean(g < 70)), TAR=float(np.mean(g > 180)), TBR54=float(np.mean(g < 54)),
                min=float(g.min()), max=float(g.max()))


def run(job):
    import time
    stage, sched, protocol, point, x, patient, seed = job
    tic = time.time()
    env = simulate(x, patient, seed, SCHEDULES[sched])
    row = dict(stage=stage, schedule=sched, protocol=protocol, point=point, patient=patient, seed=seed)
    for name, tr in (("cgm", env.CGM_hist), ("bg", env.BG_hist), ("plasma", env.plasma_hist)):
        row.update({f"{name}_{k}": v for k, v in metrics(tr).items()})
    row["n_samples"] = len(env.CGM_hist)
    row["insulin_total"] = float(np.sum(env.insulin_hist) * env.sample_time)
    row["wall_s"] = time.time() - tic
    return row


def go_incremental(jobs):
    """Append each finished row to OUT immediately (column order = OUT's header), so progress
    survives an interrupted run. Requires OUT to exist with the full header."""
    import csv
    from concurrent.futures import as_completed
    header = pd.read_csv(OUT, nrows=0).columns.tolist()
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs)):
            row = fut.result()
            with open(OUT, "a", newline="") as fh:
                csv.writer(fh).writerow([row.get(c, "") for c in header])
            print(f"{k + 1}/{len(jobs)} {row['schedule']} {row['patient']} pt{row['point']} {row['wall_s']:.0f}s",
                  flush=True)


def go(jobs):
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(run, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    if OUT.exists():  # rewrite with the union of columns (older rows lack later-added metrics)
        df = pd.concat([pd.read_csv(OUT), df], ignore_index=True)
    df.to_csv(OUT, index=False)
    return df


def proto_jobs(stage, scheds, seeds):
    return [(stage, s, p, -1, x, pt, sd) for s in scheds for p, x in (("default", X_DEFAULT), ("dangerous", X_DANGER))
            for pt in PATIENTS for sd in seeds]


def check():
    from gitbo.evaluate import evaluate_raw
    gscen.MEALS = tuple((h, g) for h, g, _ in SCHEDULES["V_best_8h60-13h80-22h100"])
    gscen.SCENARIO_ID = "trial-unpinned"
    for pt in PATIENTS:
        for x in (X_DEFAULT, X_DANGER):
            ref = evaluate_raw(x, pt, 1)
            mine = metrics(simulate(x, pt, 1, SCHEDULES["V_best_8h60-13h80-22h100"]).CGM_hist)
            assert ref == (mine["TIR"], mine["CV"], mine["TBR"]), (pt, ref, mine)
    print("check: identical to gitbo.evaluate.evaluate_raw on 6 runs")


VERIFY = ["V_old_45-70-80", "V_best_8h60-13h80-22h100", "V_F1_60-90-100"]
PROBE = ["base_exact", "A20_under20", "A30_under30", "B30_snack30_16h", "B40_snack40_16h",
         "B30x2_snacks30_10h_16h", "C_under20_snack30", "A20_on_old", "A30_on_old"]


def pareto_count(tir, cv):
    """Number of non-dominated points for (maximise TIR, minimise CV)."""
    P = np.c_[-np.asarray(tir), np.asarray(cv)]
    dom = ((P[:, None, :] >= P[None, :, :]).all(-1) & (P[:, None, :] > P[None, :, :]).any(-1))
    return int((~dom.any(1)).sum())  # dom[i, j]: j dominates i


def summary():
    df = pd.read_csv(OUT)
    extra = OUT.with_name("scenario_fixes_degen.csv")  # incremental degen driver output, if any
    if extra.exists():
        df = pd.concat([df, pd.read_csv(extra)], ignore_index=True)
    rows = []
    proto = df[df.stage.isin(["verify", "eval"])]
    deg = df[df.stage == "degen"]
    for sched in sorted(deg.schedule.unique()):
        for m in ("bg", "cgm"):
            r = dict(schedule=sched, metric=m)
            p = proto[proto.schedule == sched]
            dflt, dang = p[p.protocol == "default"], p[p.protocol == "dangerous"]
            for pt in PATIENTS:
                k = pt[-1]
                d, g = dflt[dflt.patient == pt], dang[dang.patient == pt]
                r[f"a_TIR_{k}"] = d[f"{m}_TIR"].mean()
                r[f"b_TBR_{k}"] = g[f"{m}_TBR"].mean()
                r[f"c_maxTBR_{k}"] = d[f"{m}_TBR"].max()
                z = deg[(deg.schedule == sched) & (deg.patient == pt)]
                tir, cv, tbr = z[f"{m}_TIR"].values, z[f"{m}_CV"].values, z[f"{m}_TBR"].values
                feas = tbr <= TAU
                r[f"corrTIR_TBR_{k}"] = np.corrcoef(tir, tbr)[0, 1]
                r[f"corrCV_TBR_{k}"] = np.corrcoef(cv, tbr)[0, 1]
                r[f"corrTIR_CV_{k}"] = np.corrcoef(tir, cv)[0, 1]
                r[f"corrTIR_CV_feas_{k}"] = np.corrcoef(tir[feas], cv[feas])[0, 1] if feas.sum() > 2 else np.nan
                r[f"feas_{k}"] = feas.mean()
                r[f"pareto_{k}"] = pareto_count(tir[feas], cv[feas]) if feas.any() else 0
                r[f"TIRrange_feas_{k}"] = np.ptp(tir[feas]) if feas.any() else np.nan
                d0 = d[d.seed == 0]
                if len(d0):  # feasible Sobol points that dominate the default (seed 0)
                    t0, c0 = d0[f"{m}_TIR"].item(), d0[f"{m}_CV"].item()
                    r[f"dom_default_{k}"] = int((feas & (tir >= t0) & (cv <= c0) & ((tir > t0) | (cv < c0))).sum())
                    r[f"maxTIR_feas_minus_default_{k}"] = (tir[feas].max() - t0) if feas.any() else np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT.with_name("scenario_fixes_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out.set_index(["schedule", "metric"]).T.round(3).to_string())


def main(stage, scheds=None):
    if stage == "check":
        check()
    elif stage == "verify":
        go(proto_jobs("verify", VERIFY, SEEDS))
    elif stage == "probe":
        go(proto_jobs("probe", scheds or PROBE, (0,)))
    elif stage == "eval":
        go(proto_jobs("eval", scheds, SEEDS))
    elif stage == "degen":
        X = qmc.Sobol(d=32, scramble=True, seed=0).random(64)
        go_incremental([("degen", s, "sobol", i, X[i], pt, 0) for s in scheds for pt in PATIENTS for i in range(64)])
    elif stage == "summary":
        summary()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else None)
