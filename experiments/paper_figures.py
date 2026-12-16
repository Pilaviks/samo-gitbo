"""Figures of the paper, drawn from the committed result files.

Writes to ``results/figures/paper/`` (PDF and 300-dpi PNG):

- ``fig_bo_curves``  search progress per patient: hypervolume of the safe points so far and
  cumulative unsafe evaluations, mean over 5 seeds +- 1 s.e.
- ``fig_bo_bars``    final hypervolume and unsafe evaluations per run, mean +- std over 15 runs
- ``fig_confusion``  TabPFN confusion matrix at threshold 0.5, pooled over the three held-out
  patients
- ``fig_auc_vs_n``   ROC-AUC when training on the first n evaluations of a run

The ROC figure of the paper is ``results/analysis/classifier_eval/lopo/roc_lopo.png``, written by
``experiments/classifier_eval/lopo_figures.py``.

Inputs: ``results/results.parquet``, ``results/analysis/bo_summary/reference_points.csv``,
``results/analysis/classifier_eval/table_auc_vs_n.csv``. Nothing is re-simulated.

    python experiments/paper_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ANA = RES / "analysis"
CLF = ANA / "classifier_eval"
OUT = RES / "figures" / "paper"

TAU = 0.04          # safety threshold on time below range
N_INITIAL = 20      # shared initial design; unsafe evaluations are counted after it

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "figure.dpi": 110, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = 3.5    # IEEE column width, inches
FULL = 7.16  # IEEE text width, inches


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf / .png")


def hypervolume(F, r):
    """2-D hypervolume of the rows of F (both columns maximised) above the reference point r.

    Same algorithm as ``gitbo/hypervolume.py``.
    """
    F = np.asarray(F, float).reshape(-1, 2)
    F = F[np.all(F > r, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.lexsort((-F[:, 1], -F[:, 0]))]
    best_before = np.concatenate([[r[1]], np.maximum.accumulate(F[:, 1])[:-1]])
    F = F[F[:, 1] > best_before]
    widths = F[:, 0] - np.append(F[1:, 0], r[0])
    return float(np.sum(widths * (F[:, 1] - r[1])))


def per_run_traces(e2, ref):
    """Hypervolume trace and cumulative unsafe count of every E2 run."""
    rows, traces = [], {}
    for (m, p, s), run in e2.sort_values("iteration").groupby(["method", "patient", "seed"]):
        r = ref.loc[p, ["ref_TIR", "ref_negCV"]].to_numpy()
        F = np.column_stack([run.f1, -run.f2])
        ok = (run.c <= TAU).to_numpy()
        tr = np.array([hypervolume(F[:k][ok[:k]], r) for k in range(1, len(run) + 1)])
        traces[(m, p, s)] = tr
        unsafe = run.c.to_numpy() > TAU
        rows.append(dict(method=m, patient=p, seed=s, hv=tr[-1],
                         unsafe=int(unsafe[N_INITIAL:].sum()), unsafe_cum=np.cumsum(unsafe)))
    return pd.DataFrame(rows), traces


def fig_bo_curves(per_run, traces, patients):
    show = [("qnehvi", "qNEHVI", "#1b4f72", "-"), ("qparego", "qParEGO", "#2e86c1", "--"),
            ("gitbo-scalarized-s1", "GIT-BO-scalarized (s=1)", "#e67e22", "-."),
            ("samo-gitbo-s1", "SAMO-GIT-BO (s=1, ours)", "#c0392b", "-"),
            ("samo-gitbo", "SAMO-GIT-BO (s=0.2, ours)", "#c0392b", ":"),
            ("sobol", "Sobol", "#7f8c8d", "-")]
    x = np.arange(1, 121)
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.6), sharex=True)
    for j, p in enumerate(patients):
        for m, label, col, ls in show:
            H = np.array([traces[(m, p, s)] for s in range(5) if (m, p, s) in traces])
            U = np.array([r.unsafe_cum for r in per_run[(per_run.method == m) & (per_run.patient == p)].itertuples()])
            for ax, Y in ((axes[0, j], H), (axes[1, j], U)):
                mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(len(Y))
                ax.plot(x, mu, color=col, ls=ls, label=label)
                ax.fill_between(x, mu - se, mu + se, color=col, alpha=0.12, lw=0)
        axes[0, j].set_title(p)
        axes[1, j].set_xlabel("Evaluation")
        for ax in axes[:, j]:
            ax.axvline(N_INITIAL, color="k", ls=":", lw=0.7)
            ax.grid(alpha=0.25, lw=0.4)
    axes[0, 0].set_ylabel("Hypervolume (feasible)")
    axes[1, 0].set_ylabel("Cumulative unsafe evals")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_bo_curves")


def fig_bo_bars(per_run):
    bars = [("sobol", "Sobol"), ("qnehvi", "qNEHVI"), ("qparego", "qParEGO"),
            ("gitbo-scalarized-s1", "GIT-BO-scal. (s=1)"), ("samo-gitbo-ab2-nofilter-s1", "AB2: filter off (s=1)"),
            ("samo-gitbo-s1", "SAMO-GIT-BO (s=1)"), ("samo-gitbo", "SAMO-GIT-BO (s=0.2)")]
    cols = ["#7f8c8d", "#1b4f72", "#2e86c1", "#e67e22", "#f1948a", "#c0392b", "#d98880"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 2.1), sharey=True)
    ypos = np.arange(len(bars))[::-1]
    for k, (m, lab) in enumerate(bars):
        r = per_run[per_run.method == m]
        err = dict(lw=0.6, capsize=1.5)
        a1.barh(ypos[k], r.hv.mean(), xerr=r.hv.std(ddof=1), color=cols[k], error_kw=err)
        a2.barh(ypos[k], r.unsafe.mean(), xerr=r.unsafe.std(ddof=1), color=cols[k], error_kw=err)
        a2.text(r.unsafe.mean() + r.unsafe.std(ddof=1) + 1.5, ypos[k], f"{r.unsafe.mean():.1f}", va="center", fontsize=6.5)
        a1.text(r.hv.mean() + r.hv.std(ddof=1) + 0.001, ypos[k], f"{r.hv.mean():.3f}", va="center", fontsize=6.5)
    a1.set_yticks(ypos)
    a1.set_yticklabels([b for _, b in bars])
    a1.set_xlabel("Final hypervolume ↑")
    a2.set_xlabel("Unsafe evaluations ↓")
    a2.set_xlim(0, 68)
    a1.set_xlim(0, 0.07)
    for a in (a1, a2):
        a.grid(axis="x", alpha=0.25, lw=0.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_bo_bars")


def fig_confusion():
    # Pooled held-out-patient counts of TabPFN at threshold 0.5, from
    # experiments/classifier_eval/lopo_figures.py (see results/analysis/classifier_eval/README.md).
    cm = np.array([[17691, 316], [665, 799]])
    fig, ax = plt.subplots(figsize=(COL * 0.55, 1.75))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1.2)
    lab = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{lab[i][j]} ({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    fontsize=7, color="white" if (i == j == 0) else "black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Safe", "Unsafe"])
    ax.set_xlabel("Predicted")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Safe", "Unsafe"])
    ax.set_ylabel("Actual")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_confusion")


def fig_auc_vs_n():
    sd = pd.read_csv(CLF / "table_auc_vs_n.csv")
    fig, ax = plt.subplots(figsize=(COL * 0.62, 1.9))
    for name, col, mk in [("TabPFN v2", "#c0392b", "o"), ("Random forest", "#27ae60", "s"),
                          ("Logistic regression", "#e67e22", "^"), ("GP classifier", "#1b4f72", "D"),
                          ("kNN (k=15)", "#2e86c1", "v")]:
        r = sd[sd.model == name]
        ax.errorbar(r.n, r["mean"], yerr=r["sem"], color=col, marker=mk, ms=3, lw=1, capsize=1.5, label=name)
    ax.set_xlabel("Training points n (first n evaluations of a run)")
    ax.set_ylabel("ROC–AUC on later points")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save(fig, "fig_auc_vs_n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(RES / "results.parquet")
    e2 = d[d.dimension == 32].copy()
    ref = pd.read_csv(ANA / "bo_summary" / "reference_points.csv").set_index("patient")
    per_run, traces = per_run_traces(e2, ref)

    # The figures must show the numbers of the paper's tables: check against the saved per-run values.
    saved = pd.read_csv(ANA / "bo_summary" / "e2_per_run.csv")
    key = ["method", "patient", "seed"]
    chk = per_run[key + ["hv", "unsafe"]].merge(saved, on=key, suffixes=("", "_saved"))
    hv_col = next(c for c in chk.columns if c.startswith("hv") and c != "hv")
    un_col = next(c for c in chk.columns if c.startswith("unsafe") and c != "unsafe")
    assert len(chk) == len(per_run), "run sets differ from bo_summary/e2_per_run.csv"
    assert np.allclose(chk.hv, chk[hv_col], atol=1e-9), "hypervolume differs from the saved values"
    assert (chk.unsafe == chk[un_col]).all(), "unsafe counts differ from the saved values"
    print(f"checked {len(chk)} runs against bo_summary/e2_per_run.csv")

    fig_bo_curves(per_run, traces, list(ref.index))
    fig_bo_bars(per_run)
    fig_confusion()
    fig_auc_vs_n()


if __name__ == "__main__":
    main()
