"""Calibration gate (SPEC §8, N3): is P(feasible) roughly calibrated on held-out observed points?

Reads ``results/results.parquet`` (read-only; the E2 v2 baseline runs). For every run (method x
patient x seed, 120 points), a seeded 20% of the points is held out, the models are fitted on the
other 80% and predict the held-out points. Predictions are pooled across runs and scored with
`feasibility.calibration_report`: Brier score, ECE with its bin count, and the reliability bins.

Models: the TabPFN v2 classifier, one raw forward pass (the method's default), the packaged
``TabPFNClassifier`` with one estimator (``sklearn``), and the GP on ``c`` with
``Phi((tau - mu) / sigma)`` (AB1, and the model class the constrained baselines use).

Caveat: the baselines' points are not the method's; BO runs concentrate near good regions.

    .venv/bin/python experiments/calibration_check.py --threads 4
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from gitbo.feasibility import FeasibilityModel, GPFeasibility, calibration_report, feasible_label
from gitbo.results import RESULTS_PATH, decode, read_results

HOLDOUT = 0.2
N_BINS = 10
MODELS = {
    "tabpfn-raw": lambda s: FeasibilityModel(backend="raw", seed=s),
    "tabpfn-sklearn": lambda s: FeasibilityModel(backend="sklearn", seed=s),
    "gp": lambda s: GPFeasibility(seed=s),
}


def split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded held-out indices (20%) and the rest."""
    perm = np.random.default_rng([seed, n, 20]).permutation(n)
    k = int(round(HOLDOUT * n))
    return np.sort(perm[k:]), np.sort(perm[:k])


def run(df: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, dict]:
    """Held-out predictions for every run and model. Returns (rows, seconds per model)."""
    rows, secs = [], {m: 0.0 for m in models}
    for (method, patient, seed), g in df.groupby(["method", "patient", "seed"]):
        X = np.array(decode(g.x))
        c = g.c.to_numpy()
        tr, te = split(len(g), int(seed))
        for m in models:
            t = time.perf_counter()
            p = MODELS[m](int(seed)).fit(X[tr], c[tr]).predict_proba(X[te])
            secs[m] += time.perf_counter() - t
            rows += [dict(model=m, method=method, patient=patient, seed=seed, p=pi, feasible=yi)
                     for pi, yi in zip(p, feasible_label(c[te]))]
    return pd.DataFrame(rows), secs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--methods", nargs="+", default=None, help="restrict to these run methods")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    df = read_results(RESULTS_PATH)
    if args.methods:
        df = df[df.method.isin(args.methods)]
    print(f"{df.groupby(['method', 'patient', 'seed']).ngroups} runs, {len(df)} points, "
          f"{HOLDOUT:.0%} held out per run, {N_BINS} equal-width bins\n")
    pred, secs = run(df, args.models)

    lines = []
    for keys, g in [(("all",), pred)] + list(pred.groupby("patient")) + list(pred.groupby("method")):
        for m, h in g.groupby("model", sort=False):
            r = calibration_report(h.p.to_numpy(), h.feasible.to_numpy(), N_BINS)
            lines.append(dict(subset=keys if isinstance(keys, str) else keys[0], model=m, n=r["n"],
                              feasible=h.feasible.mean(), brier=r["brier"], ece=r["ece"]))
    print(pd.DataFrame(lines).to_string(index=False, float_format=lambda v: f"{v:.3f}"), "\n")

    for m, h in pred.groupby("model", sort=False):
        r = calibration_report(h.p.to_numpy(), h.feasible.to_numpy(), N_BINS)
        b = pd.DataFrame(r["bins"])
        print(f"reliability, {m} (all runs; {secs[m]:.1f} s fitting + predicting):")
        print(b.to_string(index=False, float_format=lambda v: f"{v:.3f}"), "\n")


if __name__ == "__main__":
    main()
