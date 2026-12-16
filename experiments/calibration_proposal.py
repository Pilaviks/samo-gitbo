"""Calibration of P(feasible) at proposal time (claim N3): TabPFN classifier vs GP Phi((tau-mu)/sigma).

For every iteration of a safety-aware method (iteration >= n0), the run file stores
``p_feasible``, the classifier's probability for the point it chose, before evaluation, and the
outcome ``feasible = c <= tau``. This script scores those pairs. It reports the Brier score, the
ECE over 10 equal-width bins (`feasibility.calibration_report`) and the reliability bins, per
patient and pooled, for each method.

Methods: every method whose rows carry ``p_feasible``. These are samo-gitbo (TabPFN, filter on),
samo-gitbo-ab1-gp (GP, filter on), samo-gitbo-ab2-nofilter (TabPFN, filter off) and
samo-gitbo-v1-perobj (TabPFN). Iterations where the fallback was evaluated have no
``p_feasible`` and are left out; the report counts them.

Caveat for the paper: these are the *chosen* points. The acquisition multiplies by P(feasible)
and the filter refuses P < delta, so the probabilities sit near 1 and the sample covers the
low-P range poorly. With few infeasible outcomes, a constant predictor already has a low Brier
score. The report therefore gives the base rate and the Brier score of predicting that base rate
for every point (``brier_const``); a model is useful only if it beats that.

    .venv/bin/python experiments/calibration_proposal.py [--experiment E2]

Outputs in ``results/analysis/``: ``calibration_summary.csv``, ``calibration_bins.csv``,
``calibration.md``, ``calibration_reliability.png``.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import N_INITIAL, OUT_DIR, load_runs, mean_sd, to_markdown, write_md
from gitbo.feasibility import calibration_report

N_BINS = 10
def surrogate(method: str) -> str:
    """AB1 (``samo-gitbo-ab1-gp``, ``...-s1``) uses the GP; every other method with p_feasible TabPFN."""
    return "GP" if "ab1-gp" in method else "TabPFN"
COLORS = ["#1f6feb", "#d1495b", "#2a9d8f", "#8d6cab", "#e9a03b"]


def score(g: pd.DataFrame) -> tuple[dict, dict]:
    p, y = g.p_feasible.to_numpy(float), g.feasible.to_numpy(bool).astype(float)
    rep = calibration_report(p, y, N_BINS)
    base = y.mean()
    row = dict(n=rep["n"], n_infeasible=int((y == 0).sum()), base_rate=base,
               mean_p=p.mean(), brier=rep["brier"], brier_const=float(np.mean((base - y) ** 2)),
               ece=rep["ece"], mean_p_infeasible=p[y == 0].mean() if (y == 0).any() else np.nan,
               min_p_infeasible=p[y == 0].min() if (y == 0).any() else np.nan)
    return row, rep["bins"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", default="E2", choices=["E1", "E2"])
    ap.add_argument("--problem", help="E1 only: one benchmark name, e.g. c2dtlz2s (default: each apart)")
    args = ap.parse_args()

    df = load_runs()
    df = df[(df.experiment == args.experiment) & (df.iteration >= N_INITIAL)]
    if args.problem:
        df = df[df.patient == args.problem]
    has_p = df.groupby("method").p_feasible.apply(lambda s: s.notna().any())
    df = df[df.method.isin(has_p[has_p].index)]
    if df.empty:
        raise SystemExit("no rows with p_feasible")
    fallback = df[df.p_feasible.isna()].groupby("method").size()
    df = df[df.p_feasible.notna()].copy()
    if args.experiment == "E1":  # one synthetic problem per D: report D = 30 and D = 100 apart
        df["patient"] = df.patient + " D=" + df.dimension.astype(str)

    rows, bins = [], []
    groups = [(m, p, g) for (m, p), g in df.groupby(["method", "patient"])]
    if args.experiment == "E2":  # E1 problems (and their D) are never pooled
        groups += [(m, "all", g) for m, g in df.groupby("method")]
    for m, p, g in groups:
        r, b = score(g)
        per_seed = g.groupby(["patient", "seed"]).apply(
            lambda h: np.mean((h.p_feasible.to_numpy(float) - h.feasible.to_numpy(float)) ** 2))
        rows.append(dict(method=m, surrogate=surrogate(m), patient=p, **r,
                         brier_per_run=mean_sd(per_seed, 4), n_runs=len(per_seed)))
        bins += [dict(method=m, patient=p, lower=lo, upper=hi, count=int(c), mean_p=mp, frac_feasible=fr)
                 for lo, hi, c, mp, fr in zip(b["lower"], b["upper"], b["count"], b["mean_p"], b["frac_feasible"])]
    summary = pd.DataFrame(rows).sort_values(["patient", "method"], key=lambda s: s.replace("all", "~"))
    bins = pd.DataFrame(bins)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "" if args.experiment == "E2" else "_e1" + (f"_{args.problem}" if args.problem else "")
    summary.to_csv(OUT_DIR / f"calibration_summary{tag}.csv", index=False)
    bins.to_csv(OUT_DIR / f"calibration_bins{tag}.csv", index=False)

    # reliability diagram: one column per patient + pooled; counts underneath (log scale)
    patients = sorted(p for p in summary.patient.unique() if p != "all") + (["all"] if args.experiment == "E2" else [])
    methods = sorted(summary.method.unique())
    fig, axes = plt.subplots(2, len(patients), figsize=(3.2 * len(patients), 6.0),
                             gridspec_kw=dict(height_ratios=[3, 1]), sharex=True, squeeze=False)
    width = 1.0 / N_BINS / (len(methods) + 1)
    for j, p in enumerate(patients):
        ax, axh = axes[0, j], axes[1, j]
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
        for k, m in enumerate(methods):
            sel = summary[(summary.method == m) & (summary.patient == p)]
            if sel.empty:  # this method was not run on this problem (e.g. the -s1 variants on c2dtlz2)
                continue
            b = bins[(bins.method == m) & (bins.patient == p) & (bins["count"] > 0)]
            s = sel.iloc[0]
            ax.plot(b.mean_p, b.frac_feasible, marker="o", color=COLORS[k % len(COLORS)], lw=1.5, ms=4,
                    label=f"{m} (Brier {s.brier:.3f}, ECE {s.ece:.3f})")
            bb = bins[(bins.method == m) & (bins.patient == p)]
            axh.bar(bb.lower + (k + 0.5) * width, bb["count"], width=width, color=COLORS[k % len(COLORS)])
        ax.set_title(p if p != "all" else "pooled")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=6, loc="upper left")
        axh.set_yscale("log")
        axh.set_xlabel("predicted P(feasible)")
        if j == 0:
            ax.set_ylabel("observed feasible fraction")
            axh.set_ylabel("count")
    fig.suptitle(f"Calibration of P(feasible) at proposal time ({args.experiment}, {N_BINS} bins)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"calibration_reliability{tag}.png", dpi=200)

    show = summary[["method", "surrogate", "patient", "n", "n_infeasible", "base_rate", "mean_p",
                    "brier", "brier_const", "ece", "mean_p_infeasible", "min_p_infeasible",
                    "brier_per_run"]]
    notes = (f"Pairs (p_feasible of the chosen point, c <= 0.04), iterations >= {N_INITIAL}. "
             f"ECE over {N_BINS} equal-width bins. `brier_const` is the Brier score of always "
             "predicting the base rate; a model is useful only below it. `mean_p_infeasible` / `min_p_infeasible`: "
             "the probability the model gave the points that turned out unsafe (did it see them coming?). `brier_per_run`: mean ± sd "
             "over runs (patient × seed).\n\nIterations with the fallback (no p_feasible): "
             + (", ".join(f"{m} {n}" for m, n in fallback.items()) or "none") + ".\n\n"
             "Caveat: these are the chosen points, so P(feasible) is concentrated near 1.")
    write_md(OUT_DIR / f"calibration{tag}.md", f"Calibration at proposal time — {args.experiment}",
             [("Summary", to_markdown(show))], notes)
    print(to_markdown(show))
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
