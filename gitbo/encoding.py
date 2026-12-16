"""Encoding: the unit box <-> simglucose controller parameters.

This docstring states the contract. Nothing in
this file is stubbed out, deliberately — see the note at the bottom.

Interface
---------
::

    encode(x: np.ndarray, patient: str) -> <controller parameters>
    # x has shape (32,) and lies in [0,1]^32

The affine map (SPEC §1.1)
--------------------------
::

    x[0:24]   ->  24 hourly basal-rate multipliers
    x[24:28]  ->   4 carbohydrate-ratio multipliers   (one per time block)
    x[28:32]  ->   4 correction-factor multipliers    (one per time block)

    param_i(x) = default_i * (0.5 + x_i)        for every i in 0..31

so every parameter spans 0.5x to 1.5x of that virtual patient's own default value.

Consequences the code must honour (SPEC §1.1, §10)
--------------------------------------------------
- ``encode(0.5 * ones(32))`` returns the patient's defaults **exactly**, for all three patients.
  This is the anchor test for the entire project: if it fails, every number downstream is
  meaningless, and nothing downstream will reveal it.
- ``encode(0)`` and ``encode(1)`` land on the range endpoints.
- Every output lies inside the clinically allowed range for that parameter.

Why the optimiser works in the unit box
---------------------------------------
Keeping the surrogate, the gradients and the subspace in one uniformly-scaled space. Gradients
taken in clinical units silently reweight every direction by the magnitude of that patient's
default, which we avoid.

Note
----
No function stubs are written here. `encoding.py` and `evaluate.py` sit behind
exactly one signature — ``evaluate_raw(x, patient, seed) -> (f1, f2, c)``.
Stubbing that interface elsewhere would create a second, competing definition of it.
"""

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np
import pandas as pd

DIM = 32
N_BASAL = 24
N_BLOCKS = 4
BLOCK_HOURS = 24 // N_BLOCKS  # CR/CF blocks: 00-06, 06-12, 12-18, 18-24
LOW, HIGH = 0.5, 1.5  # multiplier range: param = default * (0.5 + x)

_PARAMS = files("simglucose") / "params"


@dataclass(frozen=True)
class ControllerParams:
    """Clinical pump parameters for one patient.

    basal: (24,) hourly basal rate, U/min (simglucose's unit)
    cr:    (4,)  carbohydrate ratio per block, g/U
    cf:    (4,)  correction factor per block, mg/dL/U
    """

    basal: np.ndarray
    cr: np.ndarray
    cf: np.ndarray

    def as_vector(self) -> np.ndarray:
        """The 32 parameters in x order: basal, CR, CF."""
        return np.concatenate([self.basal, self.cr, self.cf])


@lru_cache(maxsize=None)
def _default_vector(patient: str) -> np.ndarray:
    quest = pd.read_csv(_PARAMS / "Quest.csv")
    vparams = pd.read_csv(_PARAMS / "vpatient_params.csv")
    q = quest.loc[quest.Name == patient]
    p = vparams.loc[vparams.Name == patient]
    if len(q) != 1 or len(p) != 1:
        raise ValueError(f"unknown patient {patient!r}")
    # Same expression as simglucose's BBController, so the defaults match it bit for bit.
    basal = p.u2ss.values.item() * p.BW.values.item() / 6000
    v = np.concatenate([
        np.full(N_BASAL, basal),
        np.full(N_BLOCKS, q.CR.values.item()),
        np.full(N_BLOCKS, q.CF.values.item()),
    ])
    v.flags.writeable = False
    return v


def _split(v: np.ndarray) -> ControllerParams:
    return ControllerParams(basal=v[:N_BASAL], cr=v[N_BASAL:N_BASAL + N_BLOCKS], cf=v[N_BASAL + N_BLOCKS:])


def defaults(patient: str) -> ControllerParams:
    """The patient's own default protocol, i.e. what BBController uses."""
    return _split(_default_vector(patient).copy())


def encode(x: np.ndarray, patient: str) -> ControllerParams:
    """Map x in [0,1]^32 to clinical parameters: param_i = default_i * (0.5 + x_i)."""
    x = np.asarray(x, dtype=float)
    if x.shape != (DIM,):
        raise ValueError(f"x must have shape ({DIM},), got {x.shape}")
    if not np.all((x >= 0.0) & (x <= 1.0)):
        raise ValueError("x must lie in [0,1]^32")
    return _split(_default_vector(patient) * (LOW + x))


def decode(params: ControllerParams, patient: str) -> np.ndarray:
    """Inverse of `encode`: clinical parameters back to the unit box."""
    return params.as_vector() / _default_vector(patient) - LOW


def block_of(hour: int) -> int:
    """CR/CF block index (0..3) for an hour of the day."""
    return (hour % 24) // BLOCK_HOURS
