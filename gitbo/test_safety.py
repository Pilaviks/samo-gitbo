import inspect

import numpy as np
import pytest

from gitbo.safety import choose, fallback_protocol, filter_candidates, passes


def test_fallback_is_the_default_with_cf_one_and_a_half():
    x = fallback_protocol()
    assert x.shape == (32,)
    np.testing.assert_array_equal(x[:28], 0.5)
    np.testing.assert_array_equal(x[28:], 1.0)
    with pytest.raises(ValueError):
        fallback_protocol(30)


def test_fallback_encodes_to_cf_times_one_and_a_half():
    from gitbo.encoding import encode
    for patient in ("adult#001", "adult#002", "adult#003"):
        default, fb = encode(np.full(32, 0.5), patient), encode(fallback_protocol(), patient)
        np.testing.assert_allclose(fb.cf, 1.5 * default.cf)
        np.testing.assert_array_equal(fb.basal, default.basal)
        np.testing.assert_array_equal(fb.cr, default.cr)


def test_delta_has_no_default():
    for f in (passes, filter_candidates, choose):
        assert inspect.signature(f).parameters["delta"].default is inspect.Parameter.empty


def test_filter_refuses_below_delta_and_keeps_the_boundary():
    p = np.array([0.1, 0.5, 0.49999, 1.0, 0.0])
    np.testing.assert_array_equal(passes(p, 0.5), [False, True, False, True, False])
    np.testing.assert_array_equal(filter_candidates(np.arange(5)[:, None], p, 0.5)[:, 0], [1, 3])
    assert passes(p, None).all()  # filter off (AB2)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            passes(p, bad)


def test_choose_takes_the_best_survivor_not_the_best_overall():
    X = np.arange(4.0)[:, None] * np.ones((1, 32))
    scores = np.array([9.0, 1.0, 3.0, 3.0])
    p = np.array([0.2, 0.9, 0.8, 0.95])
    c = choose(X, scores, p, delta=0.5, fallback=fallback_protocol())
    assert c.index == 2 and not c.fallback_used  # 0 refused; 2 and 3 tie -> lowest index
    assert c.filtered == 1 and c.n_candidates == 4 and c.p_feasible == 0.8
    np.testing.assert_array_equal(c.x, X[2])
    off = choose(X, scores, p, delta=None, fallback=fallback_protocol())
    assert off.index == 0 and off.filtered == 0


def test_nothing_passes_means_fallback_never_a_relaxed_delta():
    X = np.random.default_rng(0).random((50, 32))
    p = np.full(50, 0.3)
    c = choose(X, np.arange(50.0), p, delta=0.31, fallback=fallback_protocol())
    assert c.fallback_used and c.index is None and c.p_feasible is None
    assert c.filtered == 50
    np.testing.assert_array_equal(c.x, fallback_protocol())


def test_choose_validates_lengths():
    with pytest.raises(ValueError):
        choose(np.zeros((3, 32)), np.zeros(2), np.ones(3), 0.5, fallback_protocol())
