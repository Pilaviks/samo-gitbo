import numpy as np
import pytest
import torch

from gitbo.fake import fake_evaluate
from gitbo.surrogates import GPSurrogate, Surrogate, TabPFNSurrogate

SURROGATES = [TabPFNSurrogate, GPSurrogate]


@pytest.fixture(scope="module")
def data32():
    """40 observations and 25 queries at D = 32, labelled by `fake_evaluate`'s f1."""
    rng = np.random.default_rng(0)
    X, Xq = rng.random((40, 32)), rng.random((25, 32))
    return X, np.array([fake_evaluate(x, "fake", 0)[0] for x in X]), Xq


@pytest.mark.parametrize("cls", SURROGATES)
def test_shapes_and_dtypes(cls, data32):
    X, y, Xq = data32
    s = cls().fit(X, y)
    assert isinstance(s, Surrogate)
    mean, std = s.predict_mean_std(Xq)
    assert mean.shape == std.shape == (25,)
    assert mean.dtype == std.dtype == np.float64
    assert np.all(np.isfinite(mean)) and np.all(std > 0)
    Z = s.predict_samples(Xq, 7)
    assert Z.shape == (7, 25) and Z.dtype == np.float64
    np.testing.assert_array_equal(Z, s.predict_samples(Xq, 7))  # seeded
    assert not np.array_equal(Z, s.predict_samples(Xq, 7, seed=1))


def test_gradient_capability_is_declared():
    assert TabPFNSurrogate.provides_gradients and GPSurrogate.provides_gradients  # Amendment 5


def test_gp_mean_gradient_matches_a_finite_difference():
    rng = np.random.default_rng(0)
    X = rng.random((25, 4))
    gp = GPSurrogate().fit(X, np.sin(3 * X[:, 0]) + X[:, 1] ** 2)
    Xq, h = rng.random((5, 4)), 1e-6
    G = gp.mean_gradient(Xq)
    for d in range(4):
        e = np.zeros(4)
        e[d] = h
        fd = (gp.predict_mean_std(Xq + e)[0] - gp.predict_mean_std(Xq - e)[0]) / (2 * h)
        np.testing.assert_allclose(G[:, d], fd, rtol=1e-4, atol=1e-6)


def test_tabpfn_mean_gradient_shape(data32):
    X, y, Xq = data32
    G = TabPFNSurrogate().fit(X, y).mean_gradient(Xq)
    assert G.shape == (25, 32) and G.dtype == np.float64 and np.all(np.isfinite(G))


@pytest.mark.parametrize("cls", SURROGATES)
def test_std_grows_away_from_data(cls):
    """1-D: observations only in [0, 0.3]; the model must be less sure at 0.9 than at 0.15."""
    X = np.linspace(0.0, 0.3, 12)[:, None]
    y = np.sin(6 * X[:, 0])
    _, std = cls().fit(X, y).predict_mean_std(np.array([[0.15], [0.9]]))
    assert std[1] > 2 * std[0]


@pytest.mark.parametrize("cls", SURROGATES)
def test_samples_match_mean_and_std(cls, data32):
    X, y, Xq = data32
    s = cls().fit(X, y)
    mean, std = s.predict_mean_std(Xq)
    Z = s.predict_samples(Xq, 4000)
    # Monte Carlo error on the mean is std / sqrt(4000) ~ 0.016 std; 0.1 std is ~6 standard errors
    assert np.all(np.abs(Z.mean(0) - mean) < 0.1 * std)
    np.testing.assert_allclose(Z.std(0), std, rtol=0.1)


def test_tabpfn_chunking_is_exact(data32):
    """Query rows attend only to the context, so splitting them into chunks changes nothing."""
    X, y, Xq = data32
    whole = TabPFNSurrogate(dtype=torch.float64).fit(X, y)
    chunked = TabPFNSurrogate(dtype=torch.float64, chunk=4).fit(X, y)
    np.testing.assert_allclose(chunked.predict_mean_std(Xq), whole.predict_mean_std(Xq), rtol=1e-10)
    np.testing.assert_allclose(chunked.mean_gradient(Xq), whole.mean_gradient(Xq), rtol=1e-8, atol=1e-14)


def test_tabpfn_mean_gradient_matches_finite_difference(data32):
    """SPEC §10 gradient check, on every component of 4 points, in normalised coordinates.

    Run in float64. Central differences have truncation error O(h^2) and rounding error about
    eps * |mu| / h. In float32 (eps ~ 1e-7) the rounding term is ~1e-3 at h = 1e-4, the same
    order as a gradient component, so a float32 check would test the arithmetic, not the gradient.
    In float64 both terms are below 1e-8; observed agreement is ~1e-6 of the largest component,
    so the tolerance of 1e-4 of it leaves two orders of magnitude of slack while still failing on
    any real error (a wrong sign, a missing y-scale, a gradient taken in the wrong space).
    """
    X, y, Xq = data32
    s = TabPFNSurrogate(dtype=torch.float64).fit(X, y)
    P, h, D = Xq[:4], 1e-4, X.shape[1]
    G = s.mean_gradient(P)
    E = h * np.eye(D)
    plus = (P[:, None, :] + E[None]).reshape(-1, D)  # rows are independent: one batched call
    minus = (P[:, None, :] - E[None]).reshape(-1, D)
    fd = (s.predict_mean_std(plus)[0] - s.predict_mean_std(minus)[0]).reshape(4, D) / (2 * h)
    assert np.abs(G).max() > 1e-4  # not trivially zero
    assert np.abs(G - fd).max() < 1e-4 * np.abs(G).max()


def test_tabpfn_float32_gradient_direction(data32):
    """The method runs in float32. Its gradients must point the same way as the float64 ones,
    which is what the subspace (eigenvectors of G^T G) depends on."""
    X, y, Xq = data32
    g32 = TabPFNSurrogate().fit(X, y).mean_gradient(Xq)
    g64 = TabPFNSurrogate(dtype=torch.float64).fit(X, y).mean_gradient(Xq)
    cos = np.sum(g32 * g64, 1) / (np.linalg.norm(g32, axis=1) * np.linalg.norm(g64, axis=1))
    assert cos.min() > 0.99


@pytest.mark.parametrize("cls", SURROGATES)
def test_rejects_bad_input(cls):
    with pytest.raises(ValueError):
        cls().fit(np.zeros((5, 3)), np.zeros(4))
    with pytest.raises(ValueError):
        cls().fit(np.full((5, 3), np.nan), np.zeros(5))
