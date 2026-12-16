import re
import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from gitbo import cache, scenario
from gitbo.cache import SIM_VERSION, cache_key, cached_evaluate, evaluate_batch, lookup
from gitbo.fake import fake_evaluate

X = np.random.default_rng(0).random(32)


def test_sim_version_matches_the_pin():
    req = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text()
    assert re.search(r"simglucose @ git\+\S+@([0-9a-f]{40})", req).group(1) == SIM_VERSION


def test_key_covers_every_contract_field():
    base = cache_key(X, "adult#001", 0)
    assert cache_key(X, "adult#002", 0) != base
    assert cache_key(X, "adult#001", 1) != base
    assert cache_key(X, "adult#001", 0, scenario_id="other") != base
    assert cache_key(X, "adult#001", 0, sim_version="0" * 40) != base
    assert cache_key(X, "adult#001", 0, scenario_id=scenario.SCENARIO_ID) == base


def test_key_rounds_x_to_6_decimals():
    y = X.copy()
    y[3] += 1e-9
    assert cache_key(y, "adult#001", 0) == cache_key(X, "adult#001", 0)
    y[3] += 2e-6  # a step at the 6th decimal must change the key
    assert cache_key(y, "adult#001", 0) != cache_key(X, "adult#001", 0)
    z = np.zeros(32)
    assert cache_key(z, "adult#001", 0) == cache_key(-z, "adult#001", 0)


def test_key_follows_scenario_id(monkeypatch):
    base = cache_key(X, "adult#001", 0)
    monkeypatch.setattr(scenario, "SCENARIO_ID", "changed-v2")
    assert cache_key(X, "adult#001", 0) != base


def test_miss_evaluates_once_then_hits(tmp_path):
    calls = []

    def fn(x, patient, seed):
        calls.append(1)
        return fake_evaluate(x, patient, seed)

    assert lookup(X, "adult#001", 0, tmp_path) is None
    first = cached_evaluate(X, "adult#001", 0, tmp_path, fn)
    second = cached_evaluate(X, "adult#001", 0, tmp_path, fn)
    assert first == second == fake_evaluate(X, "adult#001", 0)
    assert len(calls) == 1
    assert all(type(v) is float for v in second)


def test_scenario_change_is_a_miss(tmp_path, monkeypatch):
    cached_evaluate(X, "adult#001", 0, tmp_path, fake_evaluate)
    monkeypatch.setattr(scenario, "SCENARIO_ID", "changed-v2")
    assert lookup(X, "adult#001", 0, tmp_path) is None


def test_hit_costs_milliseconds(tmp_path):
    slow = partial(fake_evaluate, delay=0.5)
    t = time.perf_counter()
    cached_evaluate(X, "adult#001", 0, tmp_path, slow)
    miss = time.perf_counter() - t
    t = time.perf_counter()
    cached_evaluate(X, "adult#001", 0, tmp_path, slow)
    hit = time.perf_counter() - t
    assert miss >= 0.5 and hit < 0.02


def test_parallel_batch_is_process_safe(tmp_path):
    rng = np.random.default_rng(1)
    U = rng.random((8, 32))
    Xb = np.vstack([U, U[:4], U[:4]])  # duplicates race on the same keys
    slow = partial(fake_evaluate, delay=0.2)
    Y = evaluate_batch(Xb, "adult#001", 0, n_jobs=4, cache_dir=tmp_path, evaluate_fn=slow)
    expected = np.array([fake_evaluate(x, "adult#001", 0) for x in Xb])
    np.testing.assert_array_equal(Y, expected)  # in the order of X
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 8
    assert not list(tmp_path.rglob("*.tmp"))  # no half-written entries left behind
    t = time.perf_counter()
    again = evaluate_batch(Xb, "adult#001", 0, n_jobs=1, cache_dir=tmp_path, evaluate_fn=slow)
    assert time.perf_counter() - t < 0.5  # all hits
    np.testing.assert_array_equal(again, Y)


def test_real_black_box_miss_then_hit(one_day, tmp_path):
    x = np.full(32, 0.5)
    t = time.perf_counter()
    miss = cached_evaluate(x, "adult#001", 0, tmp_path)
    t_miss = time.perf_counter() - t
    t = time.perf_counter()
    hit = cached_evaluate(x, "adult#001", 0, tmp_path)
    t_hit = time.perf_counter() - t
    from gitbo.evaluate import evaluate_raw
    assert miss == hit == evaluate_raw(x, "adult#001", 0)
    assert t_miss > 0.5 and t_hit < 0.02


def test_rejects_non_finite_x_and_non_int_seed():
    with pytest.raises(ValueError):
        cache_key(np.full(32, np.nan), "adult#001", 0)
    with pytest.raises(TypeError):
        cache_key(X, "adult#001", 1.5)


def test_substitute_black_box_cannot_write_the_real_cache():
    with pytest.raises(ValueError, match="real cache"):
        cached_evaluate(X, "adult#001", 0, evaluate_fn=fake_evaluate)


def test_worker_refuses_a_different_scenario(tmp_path):
    with pytest.raises(RuntimeError, match="wrong scenario"):
        cached_evaluate(X, "adult#001", 0, tmp_path, scenario_id="not-" + scenario.SCENARIO_ID)


def test_corrupt_entry_is_a_miss(tmp_path):
    cached_evaluate(X, "adult#001", 0, tmp_path, fake_evaluate)
    (entry,) = tmp_path.rglob("*.json")
    entry.write_text('{"f1": 0.9')  # truncated
    assert lookup(X, "adult#001", 0, tmp_path) is None
    assert cached_evaluate(X, "adult#001", 0, tmp_path, fake_evaluate) == fake_evaluate(X, "adult#001", 0)
