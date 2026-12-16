"""Q11 dataset audit: 200 Sobol protocols on adult#001, seed 0.

PROVISIONAL. `gitbo.evaluate.evaluate_raw`, `gitbo.encoding.encode` and the meal schedule in
`gitbo.scenario` do not exist yet (MEALS is empty, SCENARIO_ID is "scenario-unset-v0"). This
script therefore uses a temporary wrapper over simglucose, and every choice below is a
placeholder, not the project's black box:

- meals: the 21 Sep timing-run schedule (7h 45g, 12h 70g, 18h 80g) repeated over N_DAYS = 3
- encoding: param = default * (0.5 + x); x[0:24] hourly basal, x[24:28] CR, x[28:32] CF,
  the CR/CF blocks being 00-06, 06-12, 12-18, 18-24
- controller: simglucose's BBController with those multipliers applied
- metrics: computed on CGM readings (sensor seeded with `seed`), all steps of the 3 days
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from simglucose.actuator.pump import InsulinPump
from simglucose.controller.base import Action
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.sim_engine import SimObj

from gitbo.scenario import N_DAYS

PATIENT = "adult#001"
SEED = 0
N = 200
DIM = 32
TAU = 0.04
DAILY_MEALS = ((7, 45), (12, 70), (18, 80))  # placeholder, see module docstring
START = datetime(2018, 1, 1, 0, 0, 0)
OUT = Path(__file__).resolve().parents[1] / "results" / "dataset_audit_provisional.csv"


class MultiplierBBController(BBController):
    """BBController with hourly basal and 4-block CR/CF multipliers, each 0.5x to 1.5x."""

    def __init__(self, x: np.ndarray):
        super().__init__()
        m = 0.5 + np.asarray(x, dtype=float)
        self.basal_mult, self.cr_mult, self.cf_mult = m[0:24], m[24:28], m[28:32]

    def policy(self, observation, reward, done, **kwargs):
        name = kwargs["patient_name"]
        meal = kwargs.get("meal")
        dt = kwargs.get("sample_time", 1)
        hour = kwargs["time"].hour
        block = hour // 6

        params = self.patient_params[self.patient_params.Name.str.match(name)]
        quest = self.quest[self.quest.Name.str.match(name)]
        basal = params.u2ss.values.item() * params.BW.values.item() / 6000 * self.basal_mult[hour]
        cr = quest.CR.values.item() * self.cr_mult[block]
        cf = quest.CF.values.item() * self.cf_mult[block]

        glucose = observation.CGM
        bolus = 0.0
        if meal > 0:  # same formula as BBController._bb_policy
            bolus = (meal * dt) / cr + (glucose > 150) * (glucose - self.target) / cf
        return Action(basal=basal, bolus=bolus / dt)


def evaluate_provisional(x: np.ndarray, patient: str = PATIENT, seed: int = SEED):
    """Temporary stand-in for evaluate_raw: returns (f1 TIR, f2 CV, c TBR), c as a raw float."""
    meals = [(h + 24 * d, g) for d in range(N_DAYS) for h, g in DAILY_MEALS]
    env = T1DSimEnv(
        T1DPatient.withName(patient),
        CGMSensor.withName("Dexcom", seed=seed),
        InsulinPump.withName("Insulet"),
        CustomScenario(start_time=START, scenario=meals),
    )
    s = SimObj(env, MultiplierBBController(x), timedelta(days=N_DAYS), animate=False)
    s.simulate()  # not sim(): that one also writes a CSV to disk
    cgm = s.results()["CGM"].to_numpy()
    f1 = float(np.mean((cgm >= 70) & (cgm <= 180)))
    f2 = float(np.std(cgm) / np.mean(cgm))
    c = float(np.mean(cgm < 70))
    return f1, f2, c


def main() -> None:
    # First 200 points of a 2^8 scrambled Sobol draw (same points as random(200), no balance warning).
    X = qmc.Sobol(d=DIM, scramble=True, seed=SEED).random_base2(m=8)[:N]

    with ProcessPoolExecutor() as ex:
        Y = np.array(list(ex.map(evaluate_provisional, X)))

    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(DIM)])
    df["f1"], df["f2"], df["c"] = Y[:, 0], Y[:, 1], Y[:, 2]

    label = (df["c"] <= TAU).astype(int)
    counts = label.value_counts().reindex([1, 0], fill_value=0)

    print("df.shape:", df.shape)
    print(df.head().to_string())
    print(f"\nLabel 1[c <= {TAU}] counts (1 = feasible, 0 = infeasible):")
    print(counts.to_string())
    print("\nLabel ratios:")
    print((counts / len(df)).to_string())
    print(f"feasible:infeasible = {counts[1]}:{counts[0]}")
    print("\ndf.isna().sum():")
    print(df.isna().sum().to_string())
    print("total NaN:", int(df.isna().sum().sum()))

    df.to_csv(OUT, index=False)
    print("\nsaved:", OUT)


if __name__ == "__main__":
    main()
