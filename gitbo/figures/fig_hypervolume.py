"""Figure: hypervolume vs evaluations, per patient, mean ± s.e. over seeds (E2).

Feasible points only, each patient's fixed reference point (decision 7). The dotted vertical line
marks the end of the shared initial design. Figure check 1: every trace must be non-decreasing.

    .venv/bin/python -m gitbo.figures.fig_hypervolume
"""

import numpy as np
import pandas as pd

from gitbo.baselines import N_INITIAL
from gitbo.figures.style import METHODS, MUTED, direct_labels, ordered, save, setup
from gitbo.hypervolume import hypervolume_trace
from gitbo.problem import default_reference_point
from gitbo.results import RESULTS_PATH, merge_runs, read_results

import matplotlib.pyplot as plt  # noqa: E402  (style sets the backend first)


def traces(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.dimension == 32]  # E2 only: E1 rows (patient "c2dtlz2") have no simglucose reference
    refs = {p: default_reference_point(p) for p in df.patient.unique()}
    out = []
    for (m, p, s), g in df.groupby(["method", "patient", "seed"]):
        g = g.sort_values("iteration")
        hv = hypervolume_trace(g.f1.to_numpy(), g.f2.to_numpy(), g.c.to_numpy(), refs[p])
        assert np.all(np.diff(hv) >= 0), f"hypervolume dips: {m} {p} seed {s}"
        out.append(pd.DataFrame(dict(method=m, patient=p, seed=s, evaluation=np.arange(1, len(hv) + 1), hv=hv)))
    return pd.concat(out)


def main() -> None:
    merge_runs()
    df = read_results(RESULTS_PATH)
    n_init = N_INITIAL
    t = traces(df)
    summary = (t.groupby(["method", "patient", "evaluation"]).hv
               .agg(mean="mean", se=lambda x: x.std(ddof=1) / np.sqrt(len(x)), n="size").reset_index())

    setup()
    patients = sorted(t.patient.unique())
    fig, axes = plt.subplots(1, len(patients), figsize=(7.0, 2.3), constrained_layout=True)
    for ax, p in zip(np.atleast_1d(axes), patients):
        for m in ordered(t.method.unique()):
            d = summary[(summary.method == m) & (summary.patient == p)]
            st = METHODS[m]
            ax.fill_between(d.evaluation, d["mean"] - d.se, d["mean"] + d.se, color=st["color"], alpha=0.18, lw=0)
            ax.plot(d.evaluation, d["mean"], color=st["color"], ls=st["ls"], label=st["label"])
        ax.axvline(n_init, color=MUTED, lw=0.8, ls=":")
        ax.set_title(p.replace("adult#", "Adult #"))
        ax.set_xlabel("Evaluations")
        ax.set_xlim(1, t.evaluation.max())
        ax.set_ylim(bottom=0)
    last = np.atleast_1d(axes)[-1]
    end = summary[(summary.patient == patients[-1]) & (summary.evaluation == summary.evaluation.max())]
    direct_labels(last, {m: float(end[end.method == m]["mean"].iloc[0]) for m in ordered(end.method)})
    np.atleast_1d(axes)[0].set_ylabel("Hypervolume (feasible)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    paths = save(fig, "e2_hypervolume")
    csv = paths[0].with_suffix(".csv")
    summary.to_csv(csv, index=False)
    print("wrote", *[p.name for p in paths], csv.name)


if __name__ == "__main__":
    main()
