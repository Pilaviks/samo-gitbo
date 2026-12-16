import time
from datetime import datetime, timedelta

from simglucose.simulation.env import T1DSimEnv
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.sim_engine import SimObj, sim

start_time = datetime(2018, 1, 1, 0, 0, 0)
meals = [(7, 45), (12, 70), (18, 80)]

patient = T1DPatient.withName('adult#001')
sensor = CGMSensor.withName('Dexcom', seed=1)
pump = InsulinPump.withName('Insulet')
scenario = CustomScenario(start_time=start_time, scenario=meals)
env = T1DSimEnv(patient, sensor, pump, scenario)

s = SimObj(env, BBController(), timedelta(days=1), animate=False, path='./results')

t0 = time.time()
df = sim(s)
elapsed = time.time() - t0

cgm = df['CGM']
print(f"One simulation (1 day): {elapsed:.2f} s")
print(f"TIR (70-180): {(cgm.between(70,180)).mean()*100:.1f}%")
print(f"TAR (>180)  : {(cgm > 180).mean()*100:.1f}%")
print(f"TBR (<70)   : {(cgm < 70).mean()*100:.1f}%")
