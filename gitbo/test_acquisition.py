import numpy as np
import pytest

from gitbo.acquisition import BETA, acquisition, select, ucb


def test_ucb_is_deterministic_mu_plus_beta_sigma():
    mean, std = np.array([0.0, 1.0, -2.0]), np.array([1.0, 0.0, 0.5])
    np.testing.assert_array_equal(ucb(mean, std), mean + 2.33 * std)
    assert BETA == 2.33
    np.testing.assert_array_equal(ucb(mean, std), ucb(mean, std))
    with pytest.raises(ValueError):
        ucb(mean, -std)


def test_zero_p_feasible_scores_exactly_zero():
    """SPEC §10 gate: with P(feasible) = 0 the acquisition is exactly zero."""
    rng = np.random.default_rng(0)
    mean, std = rng.normal(size=100) * 50, rng.random(100)
    p = rng.random(100)
    p[::3] = 0.0
    a = acquisition(mean, std, p)
    assert (a[::3] == 0.0).all()
    assert (a >= 0).all()


def test_negative_ucb_cannot_reward_infeasibility():
    # raw products would pick the first: -1 * 0.1 > -1 * 0.9
    a = acquisition(np.array([-1.0, -1.0, -3.0]), np.zeros(3), np.array([0.1, 0.9, 1.0]))
    assert select(np.zeros((3, 2)), a) == 1
    # a negative-UCB, nearly infeasible point against a positive-UCB feasible one
    a = acquisition(np.array([-5.0, 2.0]), np.zeros(2), np.array([0.05, 0.9]))
    assert select(np.zeros((2, 2)), a) == 1


def test_higher_ucb_and_higher_p_always_wins():
    """Over random sets: if B has a higher UCB and at least A's P(feasible), B scores higher."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = 50
        mean = rng.normal(size=n) * rng.choice([1e-3, 1, 1e3]) - rng.choice([0, 10])
        std, p = rng.random(n), rng.random(n)
        u, a = ucb(mean, std), acquisition(mean, std, p)
        better = (u[:, None] > u[None, :]) & (p[:, None] >= p[None, :]) & (p[:, None] > 0)
        assert (a[:, None] > a[None, :])[better].all()


def test_with_p_one_the_ranking_is_ucbs():
    rng = np.random.default_rng(2)
    mean, std = rng.normal(size=30) - 5, rng.random(30)
    np.testing.assert_array_equal(np.argsort(acquisition(mean, std, np.ones(30)), kind="stable"),
                                  np.argsort(ucb(mean, std), kind="stable"))


def test_all_equal_ucb_still_has_a_winner():
    a = acquisition(np.full(4, -2.0), np.zeros(4), np.array([0.2, 0.7, 0.0, 0.5]))
    assert (a > 0).sum() == 3 and select(np.zeros((4, 1)), a) == 1


def test_select_ties_go_to_the_lowest_index():
    assert select(np.zeros((5, 2)), np.array([1.0, 3.0, 3.0, 2.0, 3.0])) == 1
    with pytest.raises(ValueError):
        select(np.zeros((2, 2)), np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        select(np.zeros((3, 2)), np.array([1.0, 2.0]))


def test_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        acquisition(np.zeros(2), np.zeros(2), np.array([0.5, 1.5]))
