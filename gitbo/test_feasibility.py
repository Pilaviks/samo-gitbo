import subprocess
import sys

import numpy as np
import pytest

from gitbo.feasibility import (TAU, TEMPERATURE, FeasibilityModel, GPFeasibility, calibration_report,
                               feasible_label)

D = 32


def toy(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Feasible iff x0 <= 0.5: c = 0.08 * x0 crosses tau = 0.04 there."""
    X = np.random.default_rng(seed).random((n, D))
    return X, 0.08 * X[:, 0]


def test_tau_and_label_boundary():
    assert TAU == 0.04
    np.testing.assert_array_equal(feasible_label([0.0, 0.04, 0.0400001, 0.5]), [True, True, False, False])
    with pytest.raises(ValueError):
        feasible_label([np.nan])


def test_temperature_is_tabpfns_default():
    from tabpfn.inference_config import DEFAULT_SOFTMAX_TEMPERATURE
    assert TEMPERATURE == DEFAULT_SOFTMAX_TEMPERATURE


@pytest.mark.parametrize("backend", ["raw", "sklearn"])
def test_tabpfn_learns_a_boundary(backend):
    X, c = toy(100, 0)
    Xq, cq = toy(500, 1)
    p = FeasibilityModel(backend=backend).fit(X, c).predict_proba(Xq)
    assert p.shape == (500,) and ((p >= 0) & (p <= 1)).all()
    assert ((p > 0.5) == feasible_label(cq)).mean() > 0.9


def test_raw_is_deterministic_and_chunking_changes_nothing():
    X, c = toy(60, 2)
    Xq, _ = toy(300, 3)
    a = FeasibilityModel().fit(X, c).predict_proba(Xq)
    np.testing.assert_array_equal(a, FeasibilityModel().fit(X, c).predict_proba(Xq))
    # queries never see each other; only float32 rounding differs with the batch shape (~4e-6)
    np.testing.assert_allclose(a, FeasibilityModel(chunk=7).fit(X, c).predict_proba(Xq), atol=1e-5)


@pytest.mark.parametrize("value, expected", [(0.0, 1.0), (0.2, 0.0)])
def test_single_class_context_gives_a_constant(value, expected):
    X, _ = toy(20, 4)
    m = FeasibilityModel().fit(X, np.full(20, value))
    assert m.single_class
    np.testing.assert_array_equal(m.predict_proba(X[:5]), np.full(5, expected))


def test_gp_feasibility_is_phi_of_the_gp_on_c():
    from scipy.stats import norm

    from gitbo.surrogates import GPSurrogate
    X, c = toy(40, 5)
    Xq, cq = toy(200, 6)
    p = GPFeasibility(seed=1).fit(X, c).predict_proba(Xq)
    mu, sd = GPSurrogate(seed=1).fit(X, c).predict_mean_std(Xq)
    np.testing.assert_allclose(p, norm.cdf((TAU - mu) / sd), atol=1e-9)
    assert ((p > 0.5) == feasible_label(cq)).mean() > 0.9


def test_calibration_report_by_hand():
    r = calibration_report(np.array([0.0, 1.0, 1.0]), np.array([0, 1, 1]), n_bins=10)
    assert r["brier"] == 0.0 and r["ece"] == 0.0 and r["n_bins"] == 10
    assert r["bins"]["count"][-1] == 2  # p = 1 falls in the last, closed bin
    # two bins: [0.1, 0.3] -> 0 of 2 feasible; [0.9] -> 1 of 1
    r = calibration_report(np.array([0.1, 0.3, 0.9]), np.array([0, 0, 1]), n_bins=2)
    assert r["brier"] == pytest.approx((0.01 + 0.09 + 0.01) / 3)
    assert r["ece"] == pytest.approx((2 / 3) * 0.2 + (1 / 3) * 0.1)
    np.testing.assert_array_equal(r["bins"]["count"], [2, 1])
    with pytest.raises(ValueError):
        calibration_report(np.array([1.2]), np.array([1]), 10)
    with pytest.raises(ValueError):
        calibration_report(np.array([0.5]), np.array([0.5]), 10)


def test_results_writer_does_not_load_tabpfn():
    """`results.py` imports TAU from here; the writer and launcher must stay light."""
    code = "import sys, gitbo.results, gitbo.feasibility; print('tabpfn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
