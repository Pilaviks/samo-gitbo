"""Shared test fixtures. Simulator tests run against a small, fully bolused schedule patched in
with monkeypatch, so they stay fast and independent of the committed MEALS."""

import pytest

from gitbo import scenario

DAILY_MEALS = ((7, 45, True), (12, 70, True), (18, 80, True))  # 21 Sep timing-run meals, all bolused


def daily(n_days: int) -> tuple[tuple[float, float], ...]:
    """DAILY_MEALS repeated over n_days, in absolute hours from simulation start."""
    return tuple((h + 24 * d, g, b) for d in range(n_days) for h, g, b in DAILY_MEALS)


@pytest.fixture
def one_day(monkeypatch):
    """A one-day, three-meal test scenario (fast)."""
    monkeypatch.setattr(scenario, "N_DAYS", 1)
    monkeypatch.setattr(scenario, "MEALS", daily(1))
    monkeypatch.setattr(scenario, "SCENARIO_ID", "test-1day-3meal")  # never a real id


@pytest.fixture
def three_days(monkeypatch):
    """The three-day test scenario used by the provisional dangerous-protocol check."""
    monkeypatch.setattr(scenario, "N_DAYS", 3)
    monkeypatch.setattr(scenario, "MEALS", daily(3))
    monkeypatch.setattr(scenario, "SCENARIO_ID", "test-3day-3meal")
