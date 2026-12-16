"""The protocol controller: a basal-bolus controller driven by `ControllerParams`.

``ProtocolController(params)`` is simglucose's ``BBController`` with its two scalar settings
replaced by a protocol:

- basal = ``params.basal[hour]``, ``hour`` being the hour of the simulated clock;
- bolus = ``meal*dt/cr + (glucose > 150)*(glucose - target)/cf`` at meal steps (else 0), with
  ``cr = params.cr[block]``, ``cf = params.cf[block]``, ``target = 140`` — BBController's
  formula, term for term, divided by ``dt`` to give a rate in U/min.

Clock alignment: ``info["time"]`` is the end of the sample step just simulated, which is the
start of the interval the action covers — right for basal. A meal, though, was eaten *during*
the step just simulated, so its CR/CF block is taken from ``time - dt``: a meal at 05:57 is
bolused at 06:00 with the 00–06 block, as a patient would dose it.

Contract: with ``params = encoding.defaults(patient)`` (equivalently ``encode(0.5 * ones(32))``)
it reproduces ``BBController`` **bit for bit** — same actions, same CGM trace. Tested for all
three patients in `test_controller.py` (with no omitted boluses). Meals are announced: the
controller sees ``meal`` from the scenario, as BBController does — except meals listed in
``unbolused`` (clock times, from `scenario.unbolused_meal_times`), which the patient eats without
bolusing: at that step the controller sees no meal, so it gives neither a meal bolus nor a
correction (SPEC §12).
"""

from datetime import datetime, timedelta

import numpy as np
from simglucose.controller.base import Action, Controller

from gitbo.encoding import ControllerParams, block_of

TARGET: float = 140.0
"""BBController's target glucose, mg/dL."""

BOLUS_THRESHOLD: float = 150.0
"""Correction is added only above this CGM value, mg/dL (BBController's rule)."""


class ProtocolController(Controller):
    """Hourly basal, 4-block CR/CF basal-bolus controller. Stateless."""

    def __init__(self, params: ControllerParams, target: float = TARGET,
                 unbolused: frozenset[datetime] = frozenset()):
        super().__init__(init_state=None)
        self.unbolused = frozenset(unbolused)
        self.basal = np.asarray(params.basal, dtype=float)
        self.cr = np.asarray(params.cr, dtype=float)
        self.cf = np.asarray(params.cf, dtype=float)
        self.target = target

    def policy(self, observation, reward, done, **info) -> Action:
        dt = info.get("sample_time", 1)
        meal = info.get("meal")  # g/min, averaged over the sample period
        hour = info["time"].hour
        eaten_from = info["time"] - timedelta(minutes=dt)  # the step in which the meal was eaten
        block = block_of(eaten_from.hour)
        if meal > 0 and any(eaten_from <= t < info["time"] for t in self.unbolused):
            meal = 0  # eaten, never bolused
        glucose = observation.CGM

        basal = float(self.basal[hour])  # U/min
        if meal > 0:
            bolus = (meal * dt) / self.cr[block] + (glucose > BOLUS_THRESHOLD) * (
                glucose - self.target
            ) / self.cf[block]  # U
            bolus = float(bolus)
        else:
            bolus = 0
        return Action(basal=basal, bolus=bolus / dt)  # U -> U/min

    def reset(self) -> None:
        pass
