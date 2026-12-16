from datetime import datetime, timedelta

import pytest
from simglucose.simulation.scenario import CustomScenario

from gitbo import controller, encoding, evaluate, scenario

START = datetime(2018, 1, 1)


def test_empty_meals_raises(monkeypatch):
    monkeypatch.setattr(scenario, "MEALS", ())
    with pytest.raises(RuntimeError, match="unset"):
        scenario.build_scenario(START, 0)


def test_builds_custom_scenario_from_absolute_hours(monkeypatch):
    meals = ((7, 45, True), (31.5, 70, False), (66, 80, True))
    monkeypatch.setattr(scenario, "N_DAYS", 3)
    monkeypatch.setattr(scenario, "MEALS", meals)
    s = scenario.build_scenario(START, 0)
    assert isinstance(s, CustomScenario) and s.start_time == START
    assert s.get_action(datetime(2018, 1, 1, 7)).meal == 45
    assert s.get_action(datetime(2018, 1, 2, 7, 30)).meal == 70
    assert s.get_action(datetime(2018, 1, 3, 18)).meal == 80
    assert s.get_action(datetime(2018, 1, 2, 18)).meal == 0  # day-to-day variation is real


@pytest.mark.parametrize("hour", [-1, 71, 71.5, 72, 72.5, float("nan"), float("inf")])
def test_bad_hours_rejected(monkeypatch, hour):
    monkeypatch.setattr(scenario, "N_DAYS", 3)
    monkeypatch.setattr(scenario, "MEALS", ((7, 45, True), (hour, 50, True)))
    with pytest.raises(ValueError):
        scenario.build_scenario(START, 0)


def test_hour_rounding_into_horizon_rejected(monkeypatch):
    monkeypatch.setattr(scenario, "N_DAYS", 1)
    monkeypatch.setattr(scenario, "MEALS", ((22.9999, 50, True),))  # rounds into the final hour
    with pytest.raises(ValueError):
        scenario.build_scenario(START, 0)


@pytest.mark.parametrize("grams", [0, -10, float("nan")])
def test_bad_grams_rejected(monkeypatch, grams):
    monkeypatch.setattr(scenario, "MEALS", ((7, grams, True),))
    with pytest.raises(ValueError):
        scenario.build_scenario(START, 0)


def test_duplicate_minute_rejected(monkeypatch):
    monkeypatch.setattr(scenario, "MEALS", ((7, 45, True), (7.001, 20, True)))
    with pytest.raises(ValueError):
        scenario.build_scenario(START, 0)


def fingerprint() -> str:
    """Everything that changes evaluate_raw's output besides x, patient, seed and the sim SHA."""
    import hashlib

    parts = (
        scenario.MEALS, scenario.N_DAYS, scenario.START.isoformat(), scenario.SENSOR, scenario.PUMP,
        scenario.DAILY_BASE, scenario.LUNCH, scenario.GRAMS_JITTER, scenario.MINUTES_JITTER,
        scenario.LUNCH_BOLUSED_DAYS, scenario.MEAL_SALT,
        tuple(scenario.meals(s) for s in range(5)) if scenario.MEALS is None else None,
        controller.TARGET, controller.BOLUS_THRESHOLD,
        encoding.LOW, encoding.HIGH, encoding.N_BLOCKS, encoding.BLOCK_HOURS,
        evaluate.TIR_LOW, evaluate.TIR_HIGH, evaluate.METRIC_TRACE,
    )
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


# One entry per SCENARIO_ID ever used. Never edit an existing entry: bump SCENARIO_ID instead.
PINNED = {
    "scenario-unset-v0": "7ba7723b375226ae",
    "3day-3meal-lunchomit-bg-v1": "4bda3702564b3a32",
    "3day-3meal-varied-lunchomit-bg-v2": "b2dd625ae7213c3a",
}


def test_scenario_id_pins_everything_that_changes_results():
    assert scenario.SCENARIO_ID in PINNED, "new SCENARIO_ID: add its fingerprint to PINNED"
    assert fingerprint() == PINNED[scenario.SCENARIO_ID], (
        "something in the scenario changed without bumping SCENARIO_ID (contract 3): "
        f"bump the id and pin {fingerprint()!r}"
    )


def test_meals_under_an_hour_apart_rejected(monkeypatch):
    monkeypatch.setattr(scenario, "MEALS", ((7, 45, True), (7.5, 20, True)))
    with pytest.raises(ValueError):
        scenario.build_scenario(START, 0)


def test_bolused_must_be_bool(monkeypatch):
    monkeypatch.setattr(scenario, "MEALS", ((7, 45, 1),))
    with pytest.raises(ValueError):
        scenario.build_scenario(START, 0)


def test_committed_schedule_is_seeded_and_varies_by_day():
    """Amendment 3: per-day jitter, lunch bolus skipped on 2 of 3 days, all drawn from the seed."""
    assert scenario.MEALS is None and scenario.N_DAYS == 3
    m0 = scenario.meals(0)
    assert m0 == scenario.meals(0)  # deterministic
    assert m0 != scenario.meals(1) and m0 != scenario.meals(100)
    for seed in list(range(5)) + list(range(100, 105)):
        m = scenario.meals(seed)
        scenario.build_scenario(START, seed)  # valid
        assert len(m) == 9
        for day in range(3):
            for i, (hour, grams) in enumerate(scenario.DAILY_BASE):
                h, g, b = m[3 * day + i]
                assert abs(h - (24 * day + hour)) <= 0.5 + 1e-9
                assert 0.8 * grams - 0.05 <= g <= 1.2 * grams + 0.05
                assert b or i == scenario.LUNCH
        lunches = [m[3 * d + scenario.LUNCH][2] for d in range(3)]
        assert sum(lunches) == 1  # bolused on exactly one day
        times = scenario.unbolused_meal_times(START, seed)
        assert len(times) == 2 and all(11 <= t.hour <= 12 for t in times)
    days = {tuple(m[3 * d + scenario.LUNCH][2] for d in range(3)) for m in map(scenario.meals, range(5))}
    assert len(days) > 1  # the bolused day is not always the same


def test_override_still_wins(monkeypatch):
    fixed = ((7, 45, True), (12, 70, False))
    monkeypatch.setattr(scenario, "MEALS", fixed)
    assert scenario.meals(0) == scenario.meals(3) == fixed
