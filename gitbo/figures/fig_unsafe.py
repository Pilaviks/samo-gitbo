"""Figure: cumulative unsafe evaluations (c > tau) vs evaluations, per patient, mean ± s.e. (E2).

The safety cost of each method's search: every point above zero is a protocol that, had it been
tried on a patient, would have spent more than 4% of the time below 70 mg/dL. The dotted line
marks the end of the shared initial design. Figure check 3 (the filter reduces unsafe
evaluations against filter-off) is read off this figure once the method's runs exist.

    .venv/bin/python -m gitbo.figures.fig_unsafe
"""

import numpy as np
import pandas as pd

from gitbo.baselines import N_INITIAL
from gitbo.figures.style import METHODS, MUTED, direct_labels, ordered, save, setup
from gitbo.results import RESULTS_PATH, merge_runs, read_results

import matplotlib.pyplot as plt  # noqa: E402  (style sets the backend first)


def main() -> None:
    merge_runs()
    df = read_results(RESULTS_PATH)
    df = df[df.dimension == 32].sort_values(["method", "patient", "seed", "iteration"])
    df["unsafe_cum"] = (~df.feasible.astype(bool)).groupby([df.method, df.patient, df.seed]).cumsum()
    df["evaluation"] = df.iteration + 1
    summary = (df.groupby(["method", "patient", "evaluation"]).unsafe_cum
               .agg(mean="mean", se=lambda x: x.std(ddof=1) / np.sqrt(len(x)), n="size").reset_index())

    setup()
    patients = sorted(df.patient.unique())
    fig, axes = plt.subplots(1, len(patients), figsize=(7.0, 2.3), constrained_layout=True, sharey=True)
    for ax, p in zip(np.atleast_1d(axes), patients):
        for m in ordered(df.method.unique()):
            d = summary[(summary.method == m) & (summary.patient == p)]
            st = METHODS[m]
            ax.fill_between(d.evaluation, d["mean"] - d.se, d["mean"] + d.se, color=st["color"], alpha=0.18, lw=0)
            ax.plot(d.evaluation, d["mean"], color=st["color"], ls=st["ls"], label=st["label"])
        ax.axvline(N_INITIAL, color=MUTED, lw=0.8, ls=":")
        ax.set_title(p.replace("adult#", "Adult #"))
        ax.set_xlabel("Evaluations")
        ax.set_xlim(1, df.evaluation.max())
        ax.set_ylim(bottom=0)
    axes = np.atleast_1d(axes)
    end = summary[(summary.patient == patients[-1]) & (summary.evaluation == summary.evaluation.max())]
    direct_labels(axes[-1], {m: float(end[end.method == m]["mean"].iloc[0]) for m in ordered(end.method)})
    axes[0].set_ylabel("Unsafe evaluations (cumulative)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    paths = save(fig, "e2_unsafe")
    csv = paths[0].with_suffix(".csv")
    summary.to_csv(csv, index=False)
    print("wrote", *[p.name for p in paths], csv.name)


if __name__ == "__main__":
    main()
