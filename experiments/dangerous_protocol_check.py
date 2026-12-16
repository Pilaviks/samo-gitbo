"""Dangerous-protocol check (22 Sep gate) — PROVISIONAL.

Two questions at once: is the multiplier mapping correct, and can the TBR constraint bind?

- default:    x = 0.5 everywhere  -> every multiplier 1.0, must reproduce BBController exactly
- basal_1.5x: x[0:24] = 1, rest 0.5 -> every hourly basal at 1.5x, CR/CF at default

Uses the provisional wrapper from `dataset_audit.py` (placeholder meals, placeholder encoding),
because `evaluate_raw` and `encode` do not exist yet. 3 patients, sensor seed 0, N_DAYS days.
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import numpy as np

from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.sim_engine import SimObj

from dataset_audit import DAILY_MEALS, START, TAU, MultiplierBBController, evaluate_provisional
from gitbo.scenario import N_DAYS

PATIENTS = ("adult#001", "adult#002", "adult#003")
SEED = 0

X_DEFAULT = np.full(32, 0.5)
X_BASAL_HIGH = X_DEFAULT.copy()
X_BASAL_HIGH[0:24] = 1.0
PROTOCOLS = {"default": X_DEFAULT, "basal_1.5x": X_BASAL_HIGH}


def cgm_trace(controller, patient: str) -> np.ndarray:
    meals = [(h + 24 * d, g) for d in range(N_DAYS) for h, g in DAILY_MEALS]
    env = T1DSimEnv(
        T1DPatient.withName(patient),
        CGMSensor.withName("Dexcom", seed=SEED),
        InsulinPump.withName("Insulet"),
        CustomScenario(start_time=START, scenario=meals),
    )
    s = SimObj(env, controller, timedelta(days=N_DAYS), animate=False)
    s.simulate()
    return s.results()["CGM"].to_numpy()


def identity_check(patient: str) -> bool:
    """x = 0.5 through the wrapper must give the same CGM trace as plain BBController."""
    return np.array_equal(cgm_trace(BBController(), patient), cgm_trace(MultiplierBBController(X_DEFAULT), patient))


def run(job):
    name, patient = job
    return name, patient, evaluate_provisional(PROTOCOLS[name], patient, SEED)


def main() -> None:
    jobs = [(name, p) for name in PROTOCOLS for p in PATIENTS]
    with ProcessPoolExecutor() as ex:
        identical = dict(zip(PATIENTS, ex.map(identity_check, PATIENTS)))
        rows = list(ex.map(run, jobs))

    print(f"N_DAYS = {N_DAYS}, sensor seed = {SEED}, tau = {TAU}\n")
    print("x = 0.5 reproduces BBController exactly:", identical)
    print(f"\n{'protocol':<12}{'patient':<12}{'TIR':>8}{'CV':>8}{'TBR':>8}  TBR > tau")
    for name, patient, (f1, f2, c) in rows:
        print(f"{name:<12}{patient:<12}{f1:>8.3f}{f2:>8.3f}{c:>8.3f}  {c > TAU}")


if __name__ == "__main__":
    main()
