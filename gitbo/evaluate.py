"""The black box: one expensive simglucose evaluation.

This docstring states the contract. Nothing in
this file is stubbed out, deliberately — see the note at the bottom.

Contract 4 — the evaluate boundary (SPEC §5)
--------------------------------------------
::

    evaluate_raw(x: np.ndarray, patient: str, seed: int) -> tuple[float, float, float]
    # returns (f1, f2, c)

``evaluate_raw`` is a **pure function**: no caching, no disk, no logging. The cache wrapper, the
parquet writer and the joblib parallelism sit strictly on top of it.

This is the single signature at which the two tracks meet. Nothing else is shared, which is what
lets both tracks run in parallel without blocking.

Outputs (SPEC §1.2, §1.3)
-------------------------
=========  ================================================  ==========
Symbol     Quantity                                          Direction
=========  ================================================  ==========
``f1``     time in range: fraction in [70, 180] mg/dL        maximise
``f2``     coefficient of variation: ``std / mean``          minimise
``c``      time below range: fraction under 70 mg/dL         ``c <= tau``
=========  ================================================  ==========

``c`` is returned as a **raw float** — never thresholded, never boolean. The feasibility
classifier in `feasibility.py` learns from the continuous value; handing it a bool throws away
exactly the signal it needs.

``f2`` is the coefficient of variation, **not** time above range (decision 2, frozen). CV
conflicts with ``f1`` more cleanly, so the Pareto front is non-degenerate and worth reporting.

Cost and scenario
-----------------
One evaluation is 3 simulated days (decision 3). The planning figure is **4.2 s per simulated
day, so 12.6 s per 3-day evaluation** (SPEC §7); on faster machines we measured about 9-10 s per
evaluation (13 Oct, one process, idle).
(The 21 Sep figure of 1.09 s/day is superseded.) The meal schedule and the day count belong to `scenario.py`, not
here: contract 3 depends on `SCENARIO_ID` living in exactly one place rather than being
improvised inside this module.

Correctness checks that gate this file (SPEC §10)
-------------------------------------------------
- Dangerous protocol: all 24 basal multipliers at 1.5x must raise TBR sharply against the
  default. If it does not, **stop everything** — every later result is meaningless.
- Default protocol sanity: TIR in 60–90% per patient (criterion (a) in `scenario.py`) and TBR at most ``tau`` on every patient and seed, since the default is
  the known-safe fallback.
- **Metrics are computed on true glucose** (``env.BG_hist``, the simulator's noise-free
  subcutaneous glucose), **while the controller acts on CGM** (amendment, 9 Oct): every sample of
  the run, from the initial reading through the end of day ``N_DAYS``. Sensor noise (SD ~12 mg/dL
  in simglucose's Dexcom model) produced spurious lows that decided feasibility labels near
  ``tau``; a safety claim should not rest on a simulated sensor artefact. The seed enters only
  through the Dexcom noise and, via CGM, the correction bolus. State this in the paper (SPEC §12).

Note
----
No function stubs are written here; see the matching note in `encoding.py`.
"""

import logging
import numbers
from datetime import timedelta

import numpy as np
from simglucose.actuator.pump import InsulinPump
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.sim_engine import SimObj

from gitbo import scenario
from gitbo.controller import ProtocolController
from gitbo.encoding import encode

START = scenario.START  # re-exported; the scenario owns it

# simglucose logs every meal and pump reset at INFO; evaluate_raw must not log (contract 4).
logging.getLogger("simglucose").setLevel(logging.WARNING)

TIR_LOW, TIR_HIGH = 70.0, 180.0  # mg/dL
METRIC_TRACE: str = "BG_hist"  # true glucose; the controller still acts on CGM_hist


def simulate(x: np.ndarray, patient: str, seed: int) -> T1DSimEnv:
    """Run protocol ``x`` and return the finished simglucose env (histories attached)."""
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError(f"seed must be an int, got {seed!r}")  # None would mean unseeded noise
    env = T1DSimEnv(
        T1DPatient.withName(patient),
        CGMSensor.withName(scenario.SENSOR, seed=int(seed)),
        InsulinPump.withName(scenario.PUMP),
        scenario.build_scenario(scenario.START, int(seed)),
    )
    controller = ProtocolController(encode(x, patient),
                                    unbolused=scenario.unbolused_meal_times(scenario.START, seed))
    sim = SimObj(env, controller, timedelta(days=scenario.N_DAYS), animate=False)
    sim.simulate()  # not sim(): that one writes a CSV to disk
    return env


def simulate_bg(x: np.ndarray, patient: str, seed: int) -> np.ndarray:
    """The full true-glucose trace (mg/dL) for protocol ``x``. Pure, like `evaluate_raw`."""
    return np.asarray(getattr(simulate(x, patient, seed), METRIC_TRACE), dtype=float)


def metrics(cgm: np.ndarray) -> tuple[float, float, float]:
    """(TIR, CV, TBR) of a glucose trace, as plain floats; TBR raw, never thresholded."""
    cgm = np.asarray(cgm, dtype=float)
    f1 = float(np.mean((cgm >= TIR_LOW) & (cgm <= TIR_HIGH)))
    f2 = float(np.std(cgm) / np.mean(cgm))
    c = float(np.mean(cgm < TIR_LOW))
    return f1, f2, c


def evaluate_raw(x: np.ndarray, patient: str, seed: int) -> tuple[float, float, float]:
    """One simglucose run of protocol ``x`` -> ``(f1 TIR, f2 CV, c TBR)``. Contract 4: pure."""
    return metrics(simulate_bg(x, patient, seed))
