import os

import numpy as np
import pytest

from gitbo import scenario
from gitbo.encoding import DIM
from gitbo.evaluate import evaluate_raw, metrics, simulate

X_DEFAULT = np.full(DIM, 0.5)
X_DANGEROUS = X_DEFAULT.copy()
X_DANGEROUS[0:24] = 1.0  # every hourly basal at 1.5x


def test_metrics_definitions():
    cgm = np.array([60.0, 70.0, 180.0, 181.0])
    f1, f2, c = metrics(cgm)
    assert f1 == 0.5 and c == 0.25
    assert f2 == pytest.approx(np.std(cgm) / np.mean(cgm))
    assert all(type(v) is float for v in (f1, f2, c))


def test_unset_scenario_refuses_to_run(monkeypatch):
    monkeypatch.setattr(scenario, "MEALS", ())
    with pytest.raises(RuntimeError):
        evaluate_raw(X_DEFAULT, "adult#001", 0)


def test_outputs_types_ranges_determinism_and_purity(one_day, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(0).random(DIM)
    out = evaluate_raw(x, "adult#001", 0)
    assert isinstance(out, tuple) and len(out) == 3
    f1, f2, c = out
    assert all(type(v) is float for v in out)  # c is a float, not a bool
    assert 0.0 <= f1 <= 1.0 and 0.0 <= c <= 1.0 and f2 > 0.0
    assert f1 + c <= 1.0
    assert evaluate_raw(x, "adult#001", 0) == out  # deterministic, bit for bit
    assert os.listdir(tmp_path) == []  # pure: nothing written to cwd


def test_seed_changes_output(one_day):
    assert evaluate_raw(X_DEFAULT, "adult#002", 0) != evaluate_raw(X_DEFAULT, "adult#002", 1)


def test_dangerous_protocol_raises_tbr(three_days):
    _, _, c_default = evaluate_raw(X_DEFAULT, "adult#002", 0)
    _, _, c_danger = evaluate_raw(X_DANGEROUS, "adult#002", 0)
    assert c_danger > 0.04 and c_danger > c_default + 0.04


def test_metrics_are_on_true_glucose_not_cgm(one_day):
    env = simulate(X_DEFAULT, "adult#001", 0)
    out = evaluate_raw(X_DEFAULT, "adult#001", 0)
    assert out == metrics(env.BG_hist)
    assert out != metrics(env.CGM_hist)


@pytest.mark.parametrize("seed", [None, 1.0, "0", True])
def test_seed_must_be_an_int(seed):
    with pytest.raises(TypeError):
        evaluate_raw(X_DEFAULT, "adult#001", seed)


def test_basal_follows_the_clock_hour(one_day):
    """Basal hour 2 at 1.5x, hour 3 at 0.5x: insulin changes exactly in steps starting 02:00-03:57."""
    x = X_DEFAULT.copy()
    x[2], x[3] = 1.0, 0.0
    ref, mod = simulate(X_DEFAULT, "adult#001", 0), simulate(x, "adult#001", 0)
    t = np.array(ref.time_hist[:-1])  # step start times; insulin_hist[i] covers [t[i], t[i+1])
    u_ref, u_mod = np.array(ref.insulin_hist), np.array(mod.insulin_hist)
    hours = np.array([ti.hour for ti in t])
    before = t < t[0].replace(hour=2)
    assert np.array_equal(u_ref[before], u_mod[before])
    np.testing.assert_allclose(u_mod[hours == 2] / u_ref[hours == 2], 1.5, rtol=1e-3)
    np.testing.assert_allclose(u_mod[hours == 3] / u_ref[hours == 3], 0.5, rtol=1e-3)
