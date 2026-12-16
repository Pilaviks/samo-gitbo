"""Filter rejection rate, fallback rate and objective/constraint subspace alignment, per iteration.

For every method that logs contract 5 (iterations >= n0):

- ``filtered_frac = filtered / n_candidates``: the share of the candidate set the hard filter
  refused (A3). It is zero by construction when the filter is off (AB2), and null for
  gitbo-scalarized, which has no classifier.
- ``fallback``: whether nothing passed the filter, so that the known-safe fallback was evaluated.
- ``subspace_alignment``: ``||V^T u_c||`` in [0, 1], the cosine between the constraint's top
  gradient direction and the objective subspace (`subspace.subspace_alignment`). For the
  per-objective variant (V1) there is one value per objective, ``align_f1`` / ``align_f2``.

Per iteration: mean ± sd over runs (E2: 3 patients × 5 seeds, and per patient over 5 seeds;
E1: 5 seeds at each D). Per run: the mean over its 100 iterations, then mean ± sd over runs.

    .venv/bin/python experiments/filter_alignment.py

Outputs in ``results/analysis/``: ``filter_alignment_by_iteration.csv``,
``filter_alignment_summary.csv``, ``filter_alignment.md``, ``filter_alignment.png``.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import N_INITIAL, OUT_DIR, load_runs, mean_sd, parse_json, to_markdown, write_md

COLORS = ["#1f6feb", "#d1495b", "#2a9d8f", "#8d6cab", "#e9a03b", "#555555"]
METRICS = ["filtered_frac", "align", "align_f1", "align_f2"]


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, iteration) with the metrics above as float columns (NaN if absent)."""
    df = df[(df.iteration >= N_INITIAL) & df.n_candidates.notna()].copy()
    n = df.n_candidates.astype(float)
    df["filtered_frac"] = df.filtered.astype(float) / n
    df["fallback"] = df.fallback_used.astype("boolean").astype(float)
    al = [parse_json(v) for v in df.subspace_alignment]
    df["align"] = [a if isinstance(a, (int, float)) else np.nan for a in al]
    df["align_f1"] = [a[0] if isinstance(a, list) and a[0] is not None else np.nan for a in al]
    df["align_f2"] = [a[1] if isinstance(a, list) and a[1] is not None else np.nan for a in al]
    df["group"] = np.where(df.experiment == "E1",
                           "E1 " + df.patient + " D=" + df.dimension.astype(str), "E2")
    return df[["group", "experiment", "dimension", "method", "patient", "seed", "iteration",
               "filtered_frac", "fallback"] + METRICS[1:]]


def main() -> None:
    t = tidy(load_runs())
    if t.empty:
        raise SystemExit("no rows with n_candidates")

    # per iteration, over runs: pooled per group, and per patient for E2
    agg = {m: ["mean", "std", "count"] for m in METRICS + ["fallback"]}
    pooled = t.groupby(["group", "method", "iteration"]).agg(agg)
    pooled.columns = [f"{a}_{b}" for a, b in pooled.columns]
    pooled = pooled.reset_index().assign(patient="all")
    e2 = t[t.experiment == "E2"]
    per_p = e2.groupby(["group", "method", "patient", "iteration"]).agg(agg)
    per_p.columns = [f"{a}_{b}" for a, b in per_p.columns]
    by_it = pd.concat([pooled, per_p.reset_index()], ignore_index=True)
    by_it = by_it.dropna(axis=1, how="all")

    # per run (mean over iterations), then over runs
    run = t.groupby(["group", "method", "patient", "seed"]).agg(
        filtered_frac=("filtered_frac", "mean"), fallbacks=("fallback", lambda s: s.sum(min_count=1)),
        iterations=("iteration", "size"), align=("align", "mean"),
        align_f1=("align_f1", "mean"), align_f2=("align_f2", "mean"),
        align_last10=("align", lambda s: s.iloc[-10:].mean())).reset_index()
    rows = []
    for keys, g in list(run.groupby(["group", "method", "patient"])) + \
            [((gr, m, "all"), g) for (gr, m), g in run.groupby(["group", "method"])]:
        if keys[0] != "E2" and keys[2] != "all":
            continue  # E1 has a single problem; its "all" row is the whole story
        rows.append(dict(group=keys[0], method=keys[1], patient=keys[2], runs=len(g),
                         filtered_frac=mean_sd(g.filtered_frac), fallbacks="–" if g.fallbacks.isna().all() else int(g.fallbacks.sum()),
                         iterations=int(g.iterations.sum()), align=mean_sd(g["align"]),
                         align_last10=mean_sd(g["align_last10"]), align_f1=mean_sd(g["align_f1"]),
                         align_f2=mean_sd(g["align_f2"])))
    summary = pd.DataFrame(rows).sort_values(["group", "patient", "method"],
                                             key=lambda s: s.replace("all", "~"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_it.to_csv(OUT_DIR / "filter_alignment_by_iteration.csv", index=False)
    summary.to_csv(OUT_DIR / "filter_alignment_summary.csv", index=False)

    # figure: one row per group; columns = filtered fraction, alignment
    groups = sorted(t.group.unique())
    fig, axes = plt.subplots(len(groups), 2, figsize=(10, 3.2 * len(groups)), squeeze=False)
    for i, gr in enumerate(groups):
        d = by_it[(by_it.group == gr) & (by_it.patient == "all")]
        for k, m in enumerate(sorted(d.method.unique())):
            dm, col = d[d.method == m].sort_values("iteration"), COLORS[k % len(COLORS)]
            for j, (cols, ls) in enumerate([(["filtered_frac"], "-"),
                                            (["align", "align_f1", "align_f2"], None)]):
                for c, lsc in zip(cols, ["-", "--", ":"]):
                    if f"{c}_mean" not in dm or dm[f"{c}_mean"].isna().all():
                        continue
                    mu, sd = dm[f"{c}_mean"].to_numpy(float), dm[f"{c}_std"].fillna(0).to_numpy(float)
                    label = m if c in ("filtered_frac", "align") else f"{m} ({c[-2:]})"
                    axes[i, j].plot(dm.iteration, mu, color=col, ls=ls or lsc, lw=1.4, label=label)
                    axes[i, j].fill_between(dm.iteration, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
        axes[i, 0].set_ylabel(f"{gr}\nfiltered / candidates")
        axes[i, 1].set_ylabel("alignment ||V$^T$u$_c$||")
        axes[i, 1].set_ylim(0, 1.02)
        for ax in axes[i]:
            ax.set_xlabel("iteration")
            ax.legend(fontsize=6)
    axes[0, 0].set_title("Filter: refused share (mean ± sd)")
    axes[0, 1].set_title("Subspace alignment (mean ± sd)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "filter_alignment.png", dpi=200)

    notes = (f"Iterations >= {N_INITIAL}. `filtered_frac`: per run, the mean over iterations of "
             "filtered / n_candidates, then mean ± sd over runs. `fallbacks`: iterations where nothing "
             "passed the filter, summed over runs, out of `iterations`. `align`: the stacked "
             "subspace's alignment with the constraint's top gradient direction (1 = the constraint "
             "direction lies inside the objective subspace); `align_last10`: over the last 10 "
             "iterations only. `align_f1` / `align_f2`: V1, one subspace per objective. "
             "gitbo-scalarized logs the alignment of its single-objective subspace against the "
             "same TabPFN constraint gradients; it has no filter.")
    write_md(OUT_DIR / "filter_alignment.md", "Filter rate, fallback rate and subspace alignment",
             [("Summary", to_markdown(summary))], notes)
    print(to_markdown(summary))
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
