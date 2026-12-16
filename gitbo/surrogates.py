"""Surrogate models: the Surrogate ABC, TabPFNSurrogate, GPSurrogate.

Contract 1 — the Surrogate interface (SPEC §5)
----------------------------------------------
::

    class Surrogate(ABC):
        def fit(self, X, y): ...
        def predict_mean_std(self, X): ...        # -> (mean, std)
        def predict_samples(self, X, n_samples): ...

    # TabPFNSurrogate additionally:
        def mean_gradient(self, X): ...           # -> (n, D) array

Both surrogates implement the same three methods, which is what makes the TabPFN-vs-GP ablation
(AB1, 9 Oct) a configuration change rather than a rewrite. **No special-casing in the caller.**

Both supply ``mean_gradient``: `GPSurrogate` by autograd of its posterior mean (Amendment 5), so
AB1 builds the same subspace and changes only the surrogate. The caller still asks whether the
capability is there (``surrogate.provides_gradients``), never which class it is holding.

One surrogate per output: callers fit separate instances for ``f1``, ``f2`` and ``c``.

TabPFN, as used by GIT-BO (SPEC §2)
-----------------------------------
TabPFN v2, **frozen weights, in-context learning, no retraining**, inputs up to 500 dimensions.
Gradients are of the predictive mean, ``grad mu(x)``, via single-step backpropagation through
the network.

TabPFN is pretrained on millions of **synthetic** tabular datasets, never on patient data.
Getting this wrong is a factual error about the method we extend (SPEC §12).

How the TabPFN surrogate is computed — following the GIT-BO reference implementation
------------------------------------------------------------------------------------
GIT-BO (``github.com/rosenyu304/GITBO``, ``algorithms/tabpfn_wrapper.py`` and
``algorithms/_GITBO.py``) does not go through the scikit-learn ``TabPFNRegressor``. Its
preprocessing (quantile transforms, SVD features, feature shuffles) and its ensemble over
``n_estimators`` prompts run partly in NumPy and break the autograd graph. Instead it calls the
**raw v2 transformer once**, in a single forward pass:

- context: the observed ``X`` (in ``[0,1]^D``, unchanged) with ``y`` z-scored on the context;
- queries: the points to predict, appended after the context rows;
- output: logits over TabPFN's bar distribution (5000 buckets, half-normal tails) per query;
- mean: the bar distribution's mean, mapped back to the units of ``y``;
- gradient: ``torch.autograd`` of the summed means with respect to the query inputs.

This module does the same, against the tabpfn 9.0.0 API. Summing before backpropagation gives
**exact per-row gradients**, because in TabPFN a query row attends only to the context rows,
never to other queries: ``d mu(x_i) / d x_j = 0`` for ``i != j`` (checked on 10 Oct: perturbing one
query row changes the other rows' predictions by exactly 0). For the same reason, splitting the
queries into chunks changes nothing. ``mean_gradient`` differentiates ``mu`` as a function of the
query, with the context held fixed — so evaluating it *at* the observed points means feeding them
in as queries, not differentiating through the context.

Mean, standard deviation and gradient therefore all come from **one function**, so the gradient
is the gradient of the very mean the acquisition uses, and a finite difference of
`predict_mean_std` checks it (SPEC §10 "gradient check", `test_surrogates.py`).

Uncertainty: ``std`` is the square root of the bar distribution's variance (bucket second moments,
half-normal tails), i.e. TabPFN's own posterior predictive spread, rescaled to the units of ``y``.
It is a *predictive* spread — it includes the noise TabPFN infers from the context — whereas
`GPSurrogate` reports the latent ``f`` posterior. ``predict_samples`` draws from the full bar
distribution rather than from ``Normal(mean, std)``, because TabPFN's predictive can be skewed
(``c`` sits against its lower bound of 0) and a Gaussian would discard that.

Samples are **marginal**, independent across points, for both surrogates. TabPFN has no joint
posterior over query points, and the GP's joint over 10,000 candidates would need a 10,000 x
10,000 Cholesky; marginal sampling keeps the two surrogates interchangeable.

The checkpoint is selected explicitly. tabpfn 9.0.0's default (``model_path="auto"``) is a later
model, not v2; GIT-BO is published on v2, and v2 is what we extend.
"""

import warnings
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import ClassVar

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from tabpfn.model_loading import ModelSource, load_model_criterion_config, prepend_cache_path

TABPFN_CHECKPOINT: str = ModelSource.get_regressor_v2().default_filename
"""``tabpfn-v2-regressor.ckpt``: the TabPFN v2 regressor that GIT-BO is published on."""


class Surrogate(ABC):
    """Common interface for every surrogate. See contract 1 above."""

    provides_gradients: ClassVar[bool] = False
    """True if `mean_gradient` is available. The caller checks this, never the class."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Surrogate":
        """Fit on observed points. ``X`` is ``(n, D)``, ``y`` is ``(n,)``."""
        raise NotImplementedError

    @abstractmethod
    def predict_mean_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and standard deviation at ``X``, each ``(n,)``."""
        raise NotImplementedError

    @abstractmethod
    def predict_samples(self, X: np.ndarray, n_samples: int, seed: int | None = None) -> np.ndarray:
        """Draw ``n_samples`` marginal posterior samples at ``X``. Returns ``(n_samples, n)``.

        ``seed`` defaults to the surrogate's own, so a call is reproducible unless told otherwise.
        """
        raise NotImplementedError

    def mean_gradient(self, X: np.ndarray) -> np.ndarray:
        """Gradient of the predictive mean at ``X``, ``(n, D)``. Only if `provides_gradients`."""
        raise NotImplementedError(f"{type(self).__name__} does not supply gradients")


def _check_xy(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (len(X),):
        raise ValueError(f"expected X (n, D) and y (n,), got {X.shape} and {y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y


@lru_cache(maxsize=None)
def _load_tabpfn_v2(device: str, dtype: torch.dtype) -> tuple[torch.nn.Module, torch.nn.Module]:
    """The frozen v2 transformer and its bar distribution, loaded once per process and device.

    Downloads the checkpoint into TabPFN's cache on first use. Every `TabPFNSurrogate` shares the
    one copy: the weights are frozen, so nothing an instance does can change them.
    """
    models, criterion, _, _ = load_model_criterion_config(
        prepend_cache_path(TABPFN_CHECKPOINT), check_bar_distribution_criterion=True,
        cache_trainset_representation=False, estimator_type="regressor", version="v2",
        download_if_not_exists=True)
    model = models[0].to(device=device, dtype=dtype).eval().requires_grad_(False)
    return model, criterion.to(device=device, dtype=dtype)


class TabPFNSurrogate(Surrogate):
    """TabPFN v2 regressor, frozen, in-context. Supplies gradients.

    ``fit`` stores the context; there is no training. The transformer runs at prediction time,
    over the context plus the queries, ``chunk`` queries per forward pass (exact, see above).
    ``dtype=torch.float64`` is for gradient checks; the method runs in float32, as GIT-BO does.
    ``device`` is ``"cpu"`` by default (E2); E1 on Colab may pass ``"cuda"`` (Amendment 6). If the
    gradient pass fails on a non-CPU device, `mean_gradient` warns and recomputes it on CPU.
    """

    provides_gradients: ClassVar[bool] = True

    def __init__(self, device: str = "cpu", seed: int = 0, chunk: int = 1_000,
                 dtype: torch.dtype = torch.float32):
        self.device, self.seed, self.chunk, self.dtype = device, seed, chunk, dtype
        self._model, self._criterion = _load_tabpfn_v2(device, dtype)

    def _tensor(self, A: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(A, dtype=float), dtype=self.dtype, device=self.device)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabPFNSurrogate":
        X, y = _check_xy(X, y)
        self._Xy = (X, y)  # kept for the CPU fallback of `mean_gradient`
        self.y_mean_ = float(y.mean())
        sd = float(y.std())
        self.y_std_ = sd if sd > 1e-12 else 1.0  # constant y: z-scores are all 0 either way
        self._X = self._tensor(X)
        self._z = self._tensor((y - self.y_mean_) / self.y_std_)
        return self

    def _queries(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self._X.shape[1]:
            raise ValueError(f"expected X (n, {self._X.shape[1]}), got {X.shape}")
        return X

    def _logits(self, Xq: torch.Tensor) -> torch.Tensor:
        """Bar-distribution logits ``(n, n_bars)`` for queries ``Xq``, one forward pass."""
        x = torch.cat([self._X, Xq])[:, None, :]  # (rows, batch = 1, D): context, then queries
        return self._model(x, self._z[:, None])[:, 0, :]

    def _chunks(self, X: np.ndarray):
        for s in range(0, len(X), self.chunk):
            yield self._tensor(X[s:s + self.chunk])

    def predict_mean_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._queries(X)
        means, stds = [], []
        with torch.inference_mode():
            for Xq in self._chunks(X):
                logits = self._logits(Xq)
                means.append(self._criterion.mean(logits))
                stds.append(self._criterion.variance(logits).clamp_min(0).sqrt())
        mean = torch.cat(means).cpu().double().numpy() if means else np.empty(0)
        std = torch.cat(stds).cpu().double().numpy() if stds else np.empty(0)
        return mean * self.y_std_ + self.y_mean_, std * self.y_std_

    def predict_samples(self, X: np.ndarray, n_samples: int, seed: int | None = None) -> np.ndarray:
        """Samples from the bar distribution itself: a bucket by its probability, then a point
        uniform within it, or from the half-normal tail for the two outer buckets."""
        X = self._queries(X)
        g = torch.Generator(device=self.device).manual_seed(self.seed if seed is None else seed)
        b = self._criterion.borders
        widths, last = b[1:] - b[:-1], len(b) - 2
        # The tails are half-normals with half their mass inside the outer bucket's width
        # (`halfnormal_with_p_weight_before`); their quantile at p is width * erfinv(p) / erfinv(0.5).
        erfinv_half = torch.special.erfinv(torch.tensor(0.5, dtype=self.dtype, device=self.device))
        out = []
        rand = lambda *shape: torch.rand(*shape, generator=g, device=self.device, dtype=self.dtype)  # noqa: E731
        with torch.inference_mode():
            for Xq in self._chunks(X):
                cdf = self._logits(Xq).softmax(-1).cumsum(-1)  # (m, n_bars)
                idx = torch.searchsorted(cdf, rand(len(Xq), n_samples) * cdf[:, -1:])
                idx = idx.clamp(0, last).T  # (n_samples, m)
                z = b[idx] + widths[idx] * rand(*idx.shape)
                tail = torch.special.erfinv(rand(*idx.shape)) / erfinv_half
                z = torch.where(idx == 0, b[1] - widths[0] * tail, z)
                z = torch.where(idx == last, b[-2] + widths[-1] * tail, z)
                out.append(z)
        Z = torch.cat(out, dim=1).cpu().double().numpy() if out else np.empty((n_samples, 0))
        return Z * self.y_std_ + self.y_mean_

    def mean_gradient(self, X: np.ndarray) -> np.ndarray:
        """Gradient of the predictive mean at ``X``. Returns ``(n, D)``.

        Taken in **normalised coordinates** — never in clinical units, or every direction is
        silently reweighted by the magnitude of that patient's default (SPEC §1.1). ``X`` is the
        optimiser's ``[0,1]^D`` point, fed to TabPFN unchanged, so the gradient is in that space.

        Gate (SPEC §10): one component must match a finite difference, in normalised
        coordinates. `test_surrogates.py` checks every component at several points.
        """
        X = self._queries(X)
        if self.device != "cpu":
            try:
                return self._mean_gradient(X)
            except RuntimeError as e:
                warnings.warn(f"TabPFN gradients failed on {self.device} ({e!r}); recomputing on CPU")
                cpu = TabPFNSurrogate(device="cpu", seed=self.seed, chunk=self.chunk, dtype=self.dtype)
                return cpu.fit(*self._Xy)._mean_gradient(X)
        return self._mean_gradient(X)

    def _mean_gradient(self, X: np.ndarray) -> np.ndarray:
        grads = []
        with torch.enable_grad():
            for Xq in self._chunks(X):
                Xq.requires_grad_(True)
                self._criterion.mean(self._logits(Xq)).sum().backward()
                grads.append(Xq.grad.detach())
        G = torch.cat(grads).cpu().double().numpy() if grads else np.empty((0, X.shape[1]))
        return G * self.y_std_


class GPSurrogate(Surrogate):
    """Gaussian process surrogate for ablation AB1. Supplies gradients (Amendment 5).

    ``mean_gradient`` is the autograd gradient of the GP posterior mean, as GIT-BO computes it
    for its GP comparison (paper App. C), so AB1 uses the same subspace and candidates as the
    method and isolates the surrogate alone.

    BoTorch ``SingleTaskGP`` (Matern-5/2 ARD, BoTorch's default priors), with a ``Normalize``
    input transform pinned to the unit box — inputs are already in ``[0,1]^D``, so it does not
    rescale by the observed range — and a ``Standardize`` outcome transform. Hyperparameters by
    maximum marginal likelihood. ``predict_mean_std`` reports the latent ``f`` posterior.
    """

    provides_gradients: ClassVar[bool] = True

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPSurrogate":
        X, y = _check_xy(X, y)
        torch.manual_seed(self.seed)
        d = X.shape[1]
        bounds = torch.stack([torch.zeros(d, dtype=torch.float64), torch.ones(d, dtype=torch.float64)])
        self._model = SingleTaskGP(torch.tensor(X), torch.tensor(y)[:, None],
                                   input_transform=Normalize(d=d, bounds=bounds),
                                   outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(self._model.likelihood, self._model))
        return self

    def predict_mean_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            post = self._model.posterior(torch.tensor(np.asarray(X, dtype=float)))
            mean, var = post.mean.squeeze(-1), post.variance.squeeze(-1)
        return mean.numpy(), var.clamp_min(0).sqrt().numpy()

    def mean_gradient(self, X: np.ndarray) -> np.ndarray:
        """Gradient of the posterior mean at ``X``, in ``y`` units and normalised coordinates.

        Exact per row: the posterior mean at ``x_i`` depends on ``x_i`` and the data only.
        """
        Xt = torch.tensor(np.asarray(X, dtype=float), requires_grad=True)
        self._model.posterior(Xt).mean.sum().backward()
        return Xt.grad.detach().numpy()

    def predict_samples(self, X: np.ndarray, n_samples: int, seed: int | None = None) -> np.ndarray:
        mean, std = self.predict_mean_std(X)
        rng = np.random.default_rng(self.seed if seed is None else seed)
        return mean + std * rng.standard_normal((n_samples, len(mean)))
