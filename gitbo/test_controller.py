from datetime import timedelta

import numpy as np
import pytest
from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import Observation, T1DSimEnv
from simglucose.simulation.sim_engine import SimObj

from gitbo import scenario
from gitbo.controller import ProtocolController
from gitbo.encoding import DIM, block_of, defaults, encode
from gitbo.evaluate import START

PATIENTS = ("adult#001", "adult#002", "adult#003")


def run(controller, patient: str, seed: int = 0) -> T1DSimEnv:
    env = T1DSimEnv(
        T1DPatient.withName(patient),
        CGMSensor.withName("Dexcom", seed=seed),
        InsulinPump.withName("Insulet"),
        scenario.build_scenario(START, seed),
    )
    SimObj(env, controller, timedelta(days=scenario.N_DAYS), animate=False).simulate()
    return env


@pytest.mark.parametrize("patient", PATIENTS)
def test_defaults_reproduce_bbcontroller_bit_for_bit(one_day, patient):
    ref = run(BBController(), patient)
    ours = run(ProtocolController(encode(np.full(DIM, 0.5), patient)), patient)
    assert np.array_equal(ref.CGM_hist, ours.CGM_hist)
    assert np.array_equal(ref.insulin_hist, ours.insulin_hist)
    assert np.array_equal(ref.BG_hist, ours.BG_hist)


class _Obs:
    def __init__(self, cgm):
        self.CGM = cgm


def _info(hour: int, meal: float, dt: float = 3.0):
    return dict(sample_time=dt, meal=meal, time=START + timedelta(hours=hour, minutes=30),
                patient_name="adult#001")


def test_basal_follows_the_hour_and_bolus_the_block():
    d = defaults("adult#001")
    x = np.random.default_rng(1).random(DIM)
    p = encode(x, "adult#001")
    ctrl = ProtocolController(p)
    for hour in range(24):
        a = ctrl.policy(_Obs(200.0), 0, False, **_info(hour, meal=0.0))
        assert a.basal == p.basal[hour] and a.bolus == 0
        meal, dt, g = 5.0, 3.0, 200.0
        b = ctrl.policy(_Obs(g), 0, False, **_info(hour, meal=meal, dt=dt))
        k = block_of(hour)
        expected = (meal * dt / p.cr[k] + (g - 140) / p.cf[k]) / dt
        assert b.bolus == pytest.approx(expected, rel=1e-15)
    # no correction term at or below 150 mg/dL
    b = ctrl.policy(_Obs(150.0), 0, False, **_info(8, meal=5.0, dt=3.0))
    assert b.bolus == pytest.approx(5.0 / p.cr[1], rel=1e-15)
    assert not np.array_equal(p.basal, d.basal)


def test_meal_at_end_of_block_uses_that_blocks_cr():
    """A meal eaten in the 05:57-06:00 step is seen at 06:00 but belongs to block 0."""
    params = defaults("adult#001")
    cr = params.cr.copy()
    cr[0], cr[1] = 10.0, 20.0
    ctrl = ProtocolController(type(params)(basal=params.basal, cr=cr, cf=params.cf))
    info = dict(sample_time=3, meal=40 / 3, time=START + timedelta(hours=6))  # 40 g over 3 min
    action = ctrl.policy(Observation(CGM=120.0), 0, False, **info)
    assert action.bolus * 3 == pytest.approx(40 / 10.0)


def test_unbolused_meal_gets_no_bolus_and_others_are_unchanged():
    params = defaults("adult#001")
    t_lunch = START + timedelta(hours=12)
    plain = ProtocolController(params)
    skip = ProtocolController(params, unbolused=frozenset({t_lunch}))
    lunch = dict(sample_time=3, meal=70 / 3, time=t_lunch + timedelta(minutes=3))
    dinner = dict(sample_time=3, meal=80 / 3, time=START + timedelta(hours=19, minutes=3))
    high = Observation(CGM=200.0)  # would also trigger a correction
    assert plain.policy(high, 0, False, **lunch).bolus > 0
    assert skip.policy(high, 0, False, **lunch).bolus == 0
    assert skip.policy(high, 0, False, **dinner) == plain.policy(high, 0, False, **dinner)
    assert skip.policy(high, 0, False, **lunch).basal == plain.policy(high, 0, False, **lunch).basal
