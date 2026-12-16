"""The fixed scenario: meal schedule, day count, and the SCENARIO_ID constant.

Contract 3 — the cache key (SPEC §5)
------------------------------------
::

    key = sha256( x rounded to 6 decimals, patient, seed, scenario_id, sim_version )

``scenario_id`` and ``sim_version`` are part of the key. Omit either and a scenario change
silently reuses stale results, producing plausible curves that mean nothing. SPEC calls this
**the most expensive failure mode in the project, because it never crashes.**

This module exists so that `SCENARIO_ID` lives in exactly one place. That is the entire
mechanism preventing stale-cache reuse, and it only works if the id is defined here rather than
improvised inside `evaluate.py`.

    **Change the schedule, change the constant.** Every time.

Scenario, decision 3 as amended 9 and 10 Oct (Amendments 2 and 3)
------------------------------------------------------------------
3 simulated days. Three meals a day around 50 g at 07:00, 70 g at 12:00, 80 g at 19:00. **The
scenario varies from day to day, drawn from the seed** (`meals`): each meal's carbohydrate is
scaled by U(0.8, 1.2) and its time shifted by U(-30, +30) min, independently per day; and the
patient **skips the lunch bolus on two of the three days**, the seed deciding which day lunch is
bolused. Every other meal is announced and counted exactly. The controller acts on CGM; the
metrics are computed on true glucose (`evaluate.py`). The seed sets both the meals and the CGM
noise. Seeds 0–4 are for optimisation; seeds 100–104 are held out for the robustness check.

Why day-to-day variation (Amendment 3): with one identical day repeated, a daily protocol could
memorise the missed lunch — the best baselines pre-dosed it with 1.5x basal through the morning
and reached TIR 100% / TBR 0 — and such a protocol goes hypoglycaemic on the first day the
patient does bolus for lunch. A protocol must now be good across days it cannot predict.

Why the missed bolus (Amendment 2): with every meal announced and exactly counted, BBController almost never
errs high, so no plausible schedule (33 tried) brought the default to criterion (a) — adult#003
never fell below ~93% TIR, and the others lost TIR only through hypoglycaemia. Carbohydrate
under-counting (20–30%) and unannounced snacks did not help either (adult#002 stayed at 98–100%
TIR). See ``experiments/scenario_search.py`` / ``scenario_fixes.py``.

Acceptance criteria for the meal schedule
-----------------------------------------
The schedule is not free. It has to make the optimisation problem a real one, and there are two
conditions it must satisfy:

**(a) The default protocol must land at 60–90% TIR, per patient** (mean over seeds; widened from
60–85% on 9 Oct, amendment). That leaves the optimiser somewhere to go.

**(b) The dangerous protocol — all 24 basal multipliers at 1.5x — must drive TBR clearly above
``tau = 0.04``.** That makes the constraint bind.

Why, concretely
---------------
The first measurement on 21 Sep, on a one-day 3-meal schedule, gave **TIR 94.6% and TBR 0.0%**.
That schedule is too gentle on both counts, and each failure kills something specific:

- **TIR 94.6% is near the ceiling for ``f1``.** With only ~5 points of headroom there is almost
  nothing for the optimiser to improve, and no method can be distinguished from any baseline.
  A flat hypervolume curve for every method is not a null result, it is a broken benchmark.
- **TBR 0.0% means the constraint never binds**, and that is the more damaging one. With no
  infeasible points, the feasibility classifier in `feasibility.py` has **no positive class to
  learn from**, the hard filter in `safety.py` **never fires**, and the fallback path never
  executes. The entire safety contribution — **novelty claim N3**, "a safety mechanism whose
  probability model is measured, not asserted" — becomes undemonstrable. Ablation AB2 (filter on
  vs off) compares two identical numbers, and the calibration report has nothing to calibrate.

So the schedule has to be harsh enough that bad protocols are genuinely unsafe. If no schedule
satisfies both, that is a finding to raise immediately, not to absorb quietly — it would mean
rethinking the scenario rather than tuning around it.

**(c) The known-safe fallback must be feasible — TBR <= tau on every patient and every seed.**
The hard filter in `safety.py` falls back to it, so a fallback that can break the constraint is
a hole in the safety argument.

All three are checked through the real black box by ``experiments/acceptance_check.py``. The
grams were **not** tuned to pass them: the schedule was chosen once, from the search above.
"""

import math
from datetime import datetime, timedelta

import numpy as np
from simglucose.simulation.scenario import CustomScenario

START: datetime = datetime(2018, 1, 1, 0, 0, 0)
"""Simulation start: midnight, so the clock hour is the hour of day for basal and CR/CF."""

SENSOR: str = "Dexcom"
"""CGM model; sets the 3-minute sample time and the noise process. Seeded per evaluation."""

PUMP: str = "Insulet"
"""Pump model; sets insulin quantisation."""

N_DAYS: int = 3
"""Simulated days per evaluation (decision 3). Drives the ~3.3 s per-evaluation cost."""

DAILY_BASE: tuple[tuple[float, float], ...] = ((7, 50), (12, 70), (19, 80))
"""Nominal meals of a day, ``(hour of day, grams)``: breakfast, lunch, dinner."""

LUNCH: int = 1
"""Index of lunch in :data:`DAILY_BASE` — the meal whose bolus the patient skips."""

GRAMS_JITTER: float = 0.20
"""Each meal's grams are scaled by U(1 - j, 1 + j), per meal per day."""

MINUTES_JITTER: float = 30.0
"""Each meal's time is shifted by U(-j, +j) minutes, per meal per day."""

LUNCH_BOLUSED_DAYS: int = 1
"""Days (of N_DAYS) on which lunch is bolused; the seed picks which. Skipped on the others."""

MEAL_SALT: int = 20261010
"""Separates the meal stream from every other use of the seed (the CGM noise has its own)."""

MEALS: tuple[tuple[float, float, bool], ...] | None = None
"""A fixed ``(hour, grams, bolused)`` schedule that **overrides** the seeded one — for tests and
trial schedules only. ``None`` (the committed value) means `meals` draws the schedule from the
seed; an empty tuple means the scenario is unset and nothing runs.

``bolused = False`` means the patient eats the meal but takes no bolus for it: the controller
is not told about it, so it gets neither a meal bolus nor a correction at that step.

Convention (for `meals` output and for an override): ``hour`` is **absolute hours from simulation start** (start is midnight of day 1),
with ``0 <= hour < 24 * N_DAYS - 1`` (no meal in the final hour, which could otherwise fall in
the last sample step and go unbolused) — so ``(31, 70)`` is 07:00 on day 2, and the schedule can vary
from day to day. Fractional hours are allowed and are rounded to the minute, as simglucose does.
``grams`` is carbohydrate, ``> 0``. Meals must be at least an hour apart, so no two meals share
a sample step (simglucose silently drops all but the first meal at a given minute). An empty schedule means
the scenario is unset: :func:`build_scenario` raises rather than run a meal-free simulation.
"""

SCENARIO_ID: str = "3day-3meal-varied-lunchomit-bg-v2"
"""Identity of the scenario, and a component of every cache key and every results row.

History: ``scenario-unset-v0`` (no meals); ``3day-3meal-lunchomit-bg-v1`` (9 Oct, one identical
day repeated, lunch never bolused); this one (10 Oct, seeded day-to-day variation). **Change the schedule, change the id**,
and never reuse an id across two different scenarios.

It covers more than the meals: anything that changes ``evaluate_raw``'s output without changing
``x``, ``patient``, ``seed`` or the simglucose SHA (start time, sensor, pump, controller target,
encoding range and blocks, metric bounds). ``test_scenario.py`` pins a fingerprint of all of them
to this id, so editing any of them fails the suite until the id is bumped and the pin updated.
"""


def meals(seed: int) -> tuple[tuple[float, float, bool], ...]:
    """The ``(hour, grams, bolused)`` schedule of one evaluation, drawn from ``seed``.

    Deterministic in ``seed``; hours are absolute from :data:`START` and rounded to the minute.
    Returns :data:`MEALS` instead if an override is set.
    """
    if MEALS is not None:
        if not MEALS:
            raise RuntimeError(
                f"MEALS is empty: the scenario is unset ({SCENARIO_ID!r}). Set MEALS to None for "
                "the seeded schedule, or to a fixed schedule for a trial."
            )
        return MEALS
    rng = np.random.default_rng([MEAL_SALT, int(seed)])
    bolused_day = set(rng.choice(N_DAYS, size=LUNCH_BOLUSED_DAYS, replace=False).tolist())
    out = []
    for day in range(N_DAYS):
        for i, (hour, grams) in enumerate(DAILY_BASE):
            shift = rng.uniform(-MINUTES_JITTER, MINUTES_JITTER)
            scale = rng.uniform(1 - GRAMS_JITTER, 1 + GRAMS_JITTER)
            minute = round((24 * day + hour) * 60 + shift)
            out.append((minute / 60, round(grams * scale, 1), i != LUNCH or day in bolused_day))
    return tuple(out)


def build_scenario(start_time: datetime, seed: int) -> CustomScenario:
    """Construct the simglucose scenario object for one evaluation.

    Built from `meals` (``seed`` and the constants above, or the :data:`MEALS` override) and
    :data:`N_DAYS` alone, so that the scenario the simulator runs and the scenario
    :data:`SCENARIO_ID` names cannot drift apart.

    Raises ``RuntimeError`` if the scenario is unset and ``ValueError`` if a meal hour lies
    outside ``[0, 24 * N_DAYS - 1)``, two meals are under an hour apart, or grams are not
    positive and finite.
    """
    horizon = 24 * N_DAYS - 1  # no meal in the final hour
    meals_out, minutes = [], []
    for hour, grams, bolused in meals(seed):
        hour, grams = float(hour), float(grams)
        if not isinstance(bolused, bool):
            raise ValueError(f"meal at hour {hour}: bolused must be a bool, got {bolused!r}")
        if not (math.isfinite(hour) and 0 <= hour < horizon):
            raise ValueError(f"meal hour {hour} outside [0, {horizon}) for N_DAYS = {N_DAYS}")
        if not (math.isfinite(grams) and grams > 0):
            raise ValueError(f"meal at hour {hour} has invalid grams {grams}")
        minute = round(hour * 60)
        if minute >= horizon * 60 or any(abs(minute - m) < 60 for m in minutes):
            raise ValueError(f"meal at hour {hour} is within an hour of another meal or the horizon")
        minutes.append(minute)
        meals_out.append((hour, grams))
    return CustomScenario(start_time=start_time, scenario=meals_out)


def unbolused_meal_times(start_time: datetime, seed: int) -> frozenset[datetime]:
    """Clock times of the meals the patient eats without bolusing — for the controller."""
    return frozenset(
        start_time + timedelta(minutes=round(float(hour) * 60))
        for hour, _, bolused in meals(seed) if not bolused
    )
