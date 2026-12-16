"""Figure: E1, per dimension: hypervolume and cumulative unsafe evaluations vs evaluations,
mean ± s.e. over seeds. The problem is the shifted c2dtlz2s used for claims (Amendment 7) by
default, or the original c2dtlz2 (Amendment 6).

Top row: hypervolume of the feasible points against the fixed reference point (-1.1, -1.1) in the
(f1, -f2) maximisation space, i.e. BoTorch's (1.1, 1.1) (Amendment 6). Bottom row: evaluations with
``c > tau``, i.e. infeasible C2DTLZ2 points. The dotted vertical line marks the end of the shared
initial design. Figure check 1: every hypervolume trace must be non-decreasing.

    .venv/bin/python -m gitbo.figures.fig_e1                      # c2dtlz2s -> e1_c2dtlz2s.*
    .venv/bin/python -m gitbo.figures.fig_e1 --problem c2dtlz2    # the Amendment 6 runs
"""

import argparse

import numpy as np
import pandas as pd

from gitbo.baselines import N_INITIAL
from gitbo.figures.style import METHODS, MUTED, ordered, save, setup
from gitbo.harness import REFERENCE_POINT, SCENARIOS, SHIFTED
from gitbo.hypervolume import hypervolume_trace
from gitbo.results import RESULTS_PATH, merge_runs, read_results

import matplotlib.pyplot as plt  # noqa: E402  (style sets the backend first)


def traces(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, dimension, seed, evaluation): hypervolume and cumulative unsafe count."""
    out = []
    for (m, d, s), g in df.groupby(["method", "dimension", "seed"]):
        g = g.sort_values("iteration")
        hv = hypervolume_trace(g.f1.to_numpy(), g.f2.to_numpy(), g.c.to_numpy(), REFERENCE_POINT)
        assert np.all(np.diff(hv) >= 0), f"hypervolume dips: {m} D={d} seed {s}"
        unsafe = np.cumsum(~g.feasible.to_numpy(dtype=bool))
        out.append(pd.DataFrame(dict(method=m, dimension=d, seed=s, evaluation=np.arange(1, len(g) + 1),
                                     hv=hv, unsafe=unsafe)))
    return pd.concat(out)


def summarise(t: pd.DataFrame) -> pd.DataFrame:
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))  # noqa: E731
    return (t.groupby(["method", "dimension", "evaluation"])
            .agg(hv_mean=("hv", "mean"), hv_se=("hv", se), unsafe_mean=("unsafe", "mean"),
                 unsafe_se=("unsafe", se), n=("hv", "size")).reset_index())


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 figure")
    ap.add_argument("--problem", default=SHIFTED, choices=sorted(SCENARIOS))
    problem = ap.parse_args().problem
    merge_runs()
    df = read_results(RESULTS_PATH)
    df = df[df.patient == problem]
    if df.empty:
        raise SystemExit(f"no E1 ({problem}) rows in {RESULTS_PATH}")
    summary = summarise(traces(df))

    setup()
    dims = sorted(summary.dimension.unique())
    fig, axes = plt.subplots(2, len(dims), figsize=(3.5 * len(dims), 4.2), constrained_layout=True,
                             squeeze=False)
    for j, d in enumerate(dims):
        for row, (col, ylabel) in enumerate([("hv", "Hypervolume (feasible)"),
                                             ("unsafe", "Unsafe evaluations (c > τ)")]):
            ax = axes[row, j]
            for m in ordered(summary.method.unique()):
                s = summary[(summary.method == m) & (summary.dimension == d)]
                st = METHODS[m]
                ax.fill_between(s.evaluation, s[f"{col}_mean"] - s[f"{col}_se"], s[f"{col}_mean"] + s[f"{col}_se"],
                                color=st["color"], alpha=0.18, lw=0)
                ax.plot(s.evaluation, s[f"{col}_mean"], color=st["color"], ls=st["ls"], label=st["label"])
            ax.axvline(N_INITIAL, color=MUTED, lw=0.8, ls=":")
            ax.set_xlim(1, summary.evaluation.max())
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(f"{'Shifted C2DTLZ2' if problem == SHIFTED else 'C2DTLZ2'}, D = {d}")
            else:
                ax.set_xlabel("Evaluations")
            if j == 0:
                ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    paths = save(fig, f"e1_{problem}")
    csv = paths[0].with_suffix(".csv")
    summary.to_csv(csv, index=False)
    print("wrote", *[p.name for p in paths], csv.name)


if __name__ == "__main__":
    main()
