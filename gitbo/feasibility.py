"""Probabilistic feasibility: a TabPFN classifier on 1[c <= tau].

Addition A2 (SPEC §3.1)
-----------------------
A TabPFN classifier is fitted on the binary label ``1[c(x) <= tau]`` and returns
``P(feasible | x)``. The acquisition is **multiplied** by it, so a point with
``P(feasible) = 0`` scores exactly zero whatever its objective value.

Contract 1 applies here too: this is a TabPFN model with the same frozen, in-context,
no-retraining character as the regressor in `surrogates.py`.

Constant
--------
``tau = 0.04`` (decision 11), from the 2019 international consensus on CGM metrics.

The label is computed here, from the raw float ``c`` that `evaluate.py` returns. Contract 4
requires ``c`` to arrive un-thresholded precisely so that this module owns the threshold and the
continuous value stays available for calibration.

How P(feasible) is computed
---------------------------
`FeasibilityModel` calls the **TabPFN v2 classifier** checkpoint the way `TabPFNSurrogate` calls
the regressor, and the way GIT-BO calls TabPFN: the raw transformer, **one forward pass**, no
ensemble, no preprocessing. Context: the observed ``X`` in ``[0,1]^D`` with labels
``0 = infeasible``, ``1 = feasible``; queries appended after it. The two class logits are divided
by TabPFN's default softmax temperature (0.9, `tabpfn.inference_config`) and softmaxed.
``backend="sklearn"`` instead runs the packaged ``TabPFNClassifier`` (its preprocessing, one
estimator), kept for the calibration comparison; it is about 2.4x slower at 5,000 candidates.

If the context holds only one class, nothing about the boundary is known: ``P(feasible)`` is that
class's value, 1 or 0, everywhere, and `single_class` is set so the caller can log it.

`GPFeasibility` is the GP counterpart for ablation AB1 and the calibration comparison:
``P(feasible) = Phi((tau - mu_c) / sigma_c)`` from a GP on the raw ``c`` (`surrogates.GPSurrogate`,
the latent posterior). That is the probability BoTorch's constraint handling in the qNEHVI and
qParEGO baselines weights by, so the comparison is against the same model class.

Calibration is measured, not asserted (novelty claim N3, SPEC §8)
------------------------------------------------------------------
Reported on 20% held-out observed points: **Brier score**, **ECE with the bin count stated**,
and a **reliability diagram** (`calibration_report`). Gate on 27 Sep — if the model is poorly
calibrated, the pre-decided mitigation is post-hoc calibration plus a more conservative
``delta``, reported honestly. Figure check 5: the reliability diagram should lie near the
diagonal, or the probabilistic safety claim gets softened in the text.
"""

from functools import lru_cache
from typing import Literal

import numpy as np

# torch, tabpfn and scipy are imported where they are used: `results.py` imports TAU from here,
# and the results writer and the launcher should not pay for loading TabPFN.

TAU: float = 0.04
"""Feasibility threshold on time below range (decision 11). ``c(x) <= tau`` is feasible."""

TEMPERATURE: float = 0.9
"""Softmax temperature on the raw logits: TabPFN's own default,
``tabpfn.inference_config.DEFAULT_SOFTMAX_TEMPERATURE`` (asserted in `test_feasibility.py`)."""


def classifier_checkpoint() -> str:
    """The TabPFN v2 classifier checkpoint file name (tabpfn 9.0.0's v2 default)."""
    from tabpfn.model_loading import ModelSource
    return ModelSource.get_classifier_v2().default_filename


def feasible_label(c: np.ndarray, tau: float = TAU) -> np.ndarray:
    """``1[c <= tau]`` as a boolean array. The one place the threshold is applied."""
    c = np.asarray(c, dtype=float)
    if not np.isfinite(c).all():
        raise ValueError("c must be finite")
    return c <= tau


def _check_xc(X: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X, c = np.asarray(X, dtype=float), np.asarray(c, dtype=float)
    if X.ndim != 2 or c.shape != (len(X),) or len(X) == 0:
        raise ValueError(f"expected X (n, D) and c (n,), n > 0, got {X.shape} and {c.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X must be finite")
    return X, c


@lru_cache(maxsize=None)
def _load_classifier_v2(device: str, dtype):
    """The frozen v2 classifier transformer, loaded once per process and device."""
    from tabpfn.model_loading import load_model_criterion_config, prepend_cache_path
    models, _, _, _ = load_model_criterion_config(
        prepend_cache_path(classifier_checkpoint()), check_bar_distribution_criterion=False,
        cache_trainset_representation=False, estimator_type="classifier", version="v2",
        download_if_not_exists=True)
    return models[0].to(device=device, dtype=dtype).eval().requires_grad_(False)


class FeasibilityModel:
    """TabPFN v2 classifier returning ``P(feasible | x)``. ``fit`` stores the context only."""

    def __init__(self, tau: float = TAU, backend: Literal["raw", "sklearn"] = "raw",
                 device: str = "cpu", seed: int = 0, chunk: int = 1_000, dtype=None):
        import torch
        if backend not in ("raw", "sklearn"):
            raise ValueError(f"unknown backend {backend!r}")
        self.tau, self.backend, self.device, self.seed = tau, backend, device, seed
        self.chunk, self.dtype = chunk, torch.float32 if dtype is None else dtype
        if backend == "raw":
            self._model = _load_classifier_v2(device, self.dtype)

    def fit(self, X: np.ndarray, c: np.ndarray) -> "FeasibilityModel":
        """Fit on observed points and their **raw** ``c`` values.

        ``c`` arrives as continuous floats; the binary label ``1[c <= tau]`` is formed here.
        """
        X, c = _check_xc(X, c)
        y = feasible_label(c, self.tau)
        self.n_features_ = X.shape[1]
        self.single_class = bool(y.all() or not y.any())
        self._constant = float(y[0])
        if self.single_class:
            return self
        if self.backend == "raw":
            import torch
            self._X = torch.as_tensor(X, dtype=self.dtype, device=self.device)
            self._y = torch.as_tensor(y.astype(float), dtype=self.dtype, device=self.device)
        else:
            from tabpfn import TabPFNClassifier
            from tabpfn.model_loading import prepend_cache_path
            self._clf = TabPFNClassifier(model_path=prepend_cache_path(classifier_checkpoint()),
                                         device=self.device, n_estimators=1,
                                         random_state=self.seed).fit(X, y.astype(int))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return ``P(feasible | x)`` for each row of ``X``. Shape ``(n,)``, values in [0, 1]."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"expected X (n, {self.n_features_}), got {X.shape}")
        if self.single_class:
            return np.full(len(X), self._constant)
        if self.backend == "sklearn":
            return self._clf.predict_proba(X)[:, 1].astype(float)
        import torch
        out = []
        with torch.inference_mode():
            for s in range(0, len(X), self.chunk):
                Xq = torch.as_tensor(X[s:s + self.chunk], dtype=self.dtype, device=self.device)
                x = torch.cat([self._X, Xq])[:, None, :]  # (rows, batch = 1, D): context, queries
                logits = self._model(x, self._y[:, None])[:, 0, :2]  # classes 0 and 1 only
                out.append((logits / TEMPERATURE).softmax(-1)[:, 1])
        return torch.cat(out).cpu().double().numpy() if out else np.empty(0)


class GPFeasibility:
    """``P(feasible) = Phi((tau - mu_c) / sigma_c)`` from a GP on raw ``c`` (AB1, calibration)."""

    def __init__(self, tau: float = TAU, seed: int = 0):
        self.tau, self.seed = tau, seed

    def fit(self, X: np.ndarray, c: np.ndarray) -> "GPFeasibility":
        from gitbo.surrogates import GPSurrogate
        X, c = _check_xc(X, c)
        feasible_label(c, self.tau)  # validates c
        self._gp = GPSurrogate(seed=self.seed).fit(X, c)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from scipy.stats import norm
        mu, sd = self._gp.predict_mean_std(X)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = norm.cdf((self.tau - mu) / sd)
        return np.where(sd > 0, p, (mu <= self.tau).astype(float))


def calibration_report(p_feasible: np.ndarray, feasible: np.ndarray, n_bins: int = 10) -> dict:
    """Brier score, ECE and reliability-diagram bins on held-out points.

    The bin count is returned alongside the ECE because an ECE without its bin count is not a
    number anyone can check (SPEC §8). Bins are equal-width on ``[0, 1]``; the last bin is
    closed. ``bins`` holds, per bin: lower and upper edge, count, mean predicted probability,
    observed feasible fraction (NaN for an empty bin).
    """
    p, y = np.asarray(p_feasible, dtype=float), np.asarray(feasible, dtype=float)
    if p.shape != y.shape or p.ndim != 1 or len(p) == 0:
        raise ValueError("p_feasible and feasible must be equal-length, non-empty 1-D arrays")
    if ((p < 0) | (p > 1)).any() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("p_feasible must lie in [0, 1] and feasible must be binary")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p, frac = sum_p / count, sum_y / count
    ece = float(np.sum(np.abs(sum_p - sum_y)) / len(p))
    return dict(brier=float(np.mean((p - y) ** 2)), ece=ece, n_bins=n_bins, n=len(p),
                bins=dict(lower=edges[:-1], upper=edges[1:], count=count, mean_p=mean_p,
                          frac_feasible=frac))
