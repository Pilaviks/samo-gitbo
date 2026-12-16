"""Paired Wilcoxon signed-rank tests on E2, the family pre-registered on 19 Oct 2026.

Data: E2 only (D = 32). Each comparison pairs two methods by (patient, seed): 15 pairs when both
methods have all runs. Two metrics per comparison:

- ``hv``: final hypervolume, feasible points only, each patient's fixed reference point (decision 7);
- ``unsafe``: unsafe evaluations per run after the initial design (iterations 20–119 with c > 0.04).

Test: two-sided **exact** paired Wilcoxon signed-rank. The p-value comes from the full permutation
distribution of the signed-rank statistic over all 2^n sign flips, with mid-ranks for tied
|differences|, so it is exact given ties (scipy's ``method="exact"`` assumes no ties, so it is not
used). Zero differences are dropped (Wilcoxon's zero method). The implementation is cross-checked
against scipy's full-enumeration permutation method on every test. **Holm** correction across the
whole family (7 comparisons × 2 metrics = 14 tests).

Reported per test: n (pairs, and non-zero differences), median paired difference (first − second),
mean ± std of each side, p and the Holm-adjusted p. A comparison with fewer than 15 pairs is marked
provisional.

    .venv/bin/python experiments/stats_wilcoxon.py

Outputs: ``results/analysis/stats_wilcoxon.csv`` and ``results/analysis/stats_wilcoxon.md``.
"""

import itertools

import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, rankdata, wilcoxon

from analysis_common import OUT_DIR, to_markdown, write_md
from gitbo.feasibility import TAU
from gitbo.hypervolume import hypervolume_trace
from gitbo.problem import default_reference_point
from gitbo.results import RUNS_DIR, read_results

N_INITIAL = 20
N_PAIRS = 15

COMPARISONS = [  # (id, first, second, question), exactly as pre-registered
    ("a", "samo-gitbo-s1", "gitbo-scalarized-s1", "main safety claim"),
    ("b", "samo-gitbo-s1", "samo-gitbo-ab2-nofilter-s1", "A3 filter contribution"),
    ("c", "samo-gitbo-s1", "samo-gitbo-v1-perobj-s1", "N2: D1 stacked vs V1 per-objective"),
    ("d", "samo-gitbo-s1", "samo-gitbo", "s = 1 vs s = 0.2"),
    ("e1", "samo-gitbo-s1", "qnehvi", "vs qNEHVI"),
    ("e2", "samo-gitbo-s1", "qparego", "vs qParEGO"),
    ("f", "samo-gitbo-ab1-gp-s1", "samo-gitbo-s1", "GP vs TabPFN surrogate"),
]
METRICS = {"hv": "final hypervolume", "unsafe": "unsafe evaluations after the initial design"}


def per_run() -> pd.DataFrame:
    """One row per E2 run: method, patient, seed, hv, unsafe."""
    df = read_results(RUNS_DIR)
    df = df[df.dimension == 32]
    refs = {p: default_reference_point(p) for p in sorted(df.patient.unique())}
    rows = []
    for (m, p, s), g in df.groupby(["method", "patient", "seed"]):
        g = g.sort_values("iteration")
        hv = hypervolume_trace(g.f1.to_numpy(), g.f2.to_numpy(), g.c.to_numpy(), refs[p])[-1]
        rows.append(dict(method=m, patient=p, seed=int(s), hv=hv,
                         unsafe=int((g[g.iteration >= N_INITIAL].c > TAU).sum())))
    return pd.DataFrame(rows)


def signed_rank_exact(d: np.ndarray) -> tuple[int, float]:
    """Two-sided exact signed-rank test of the paired differences ``d``: (n non-zero, p).

    Zeros dropped; mid-ranks of |d|; p = share of the 2^n sign flips whose statistic is at least as
    far from its mean as the observed one.
    """
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0, 1.0
    r = rankdata(np.abs(d))
    t_obs = r[d > 0].sum()
    centre = r.sum() / 2
    signs = np.array(list(itertools.product((0, 1), repeat=n)), dtype=float)  # 2^n x n
    t_all = signs @ r
    p = float(np.mean(np.abs(t_all - centre) >= abs(t_obs - centre) - 1e-9))
    # cross-check against scipy's full-enumeration permutation test
    p_scipy = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided",
                             method=PermutationMethod(n_resamples=np.inf)).pvalue)
    assert abs(p - p_scipy) < 1e-9, f"exact signed-rank p {p} differs from scipy {p_scipy}"
    return n, p


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


def main() -> None:
    runs = per_run()
    rows = []
    for cid, a, b, question in COMPARISONS:
        A = runs[runs.method == a].set_index(["patient", "seed"])
        B = runs[runs.method == b].set_index(["patient", "seed"])
        keys = A.index.intersection(B.index).sort_values()
        for metric in METRICS:
            x, y = A.loc[keys, metric].to_numpy(float), B.loc[keys, metric].to_numpy(float)
            n_nonzero, p = signed_rank_exact(x - y)
            rows.append(dict(comparison=cid, question=question, metric=metric, first=a, second=b,
                             n_pairs=len(keys), n_nonzero=n_nonzero,
                             median_diff=float(np.median(x - y)) if len(keys) else np.nan,
                             first_mean=x.mean(), first_std=x.std(ddof=1), second_mean=y.mean(),
                             second_std=y.std(ddof=1), p=p, provisional=len(keys) < N_PAIRS))
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res.p.to_numpy())
    res = res[["comparison", "question", "metric", "first", "second", "n_pairs", "n_nonzero", "median_diff",
               "first_mean", "first_std", "second_mean", "second_std", "p", "p_holm", "provisional"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "stats_wilcoxon.csv", index=False)

    def fmt(v, k):
        return f"{v:.{k}f}"
    show = pd.DataFrame(dict(
        test=[f"{r.comparison}) {r.first} − {r.second}" + (" (provisional)" if r.provisional else "") for r in res.itertuples()],
        metric=res.metric, n=[f"{r.n_pairs} ({r.n_nonzero} ≠ 0)" for r in res.itertuples()],
        median_diff=[fmt(v, 4 if m == "hv" else 1) for v, m in zip(res.median_diff, res.metric)],
        first=[f"{fmt(r.first_mean, 4 if r.metric == 'hv' else 1)} ± {fmt(r.first_std, 4 if r.metric == 'hv' else 1)}" for r in res.itertuples()],
        second=[f"{fmt(r.second_mean, 4 if r.metric == 'hv' else 1)} ± {fmt(r.second_std, 4 if r.metric == 'hv' else 1)}" for r in res.itertuples()],
        p=[f"{v:.4f}" for v in res.p], p_holm=[f"{v:.4f}" for v in res.p_holm]))
    means = runs.groupby("method").agg(runs=("seed", "size"), unsafe=("unsafe", "mean"), hv=("hv", "mean"))
    notes = ("Pre-registered on 19 Oct 2026. E2 only; pairs are (patient, seed). Two-sided exact paired "
             "Wilcoxon signed-rank: full permutation distribution over all 2^n sign flips with mid-ranks for ties, "
             "zero differences dropped (`n` shows pairs and non-zero differences). Holm correction across all "
             f"{len(res)} tests. `median_diff` and the sides: first − second; `hv` = final hypervolume (feasible "
             "points, fixed per-patient reference point), `unsafe` = evaluations with c > 0.04 after the 20-point "
             "initial design. A comparison with fewer than 15 pairs is provisional.\n\n"
             "Per-method means over all E2 runs (for cross-checking): "
             + "; ".join(f"{m} {r.unsafe:.2f} unsafe, HV {r.hv:.4f} (n={r.runs})" for m, r in means.iterrows()) + ".")
    write_md(OUT_DIR / "stats_wilcoxon.md", "Paired Wilcoxon signed-rank tests — E2", [("Results", to_markdown(show))], notes)
    print(show.to_string(index=False))
    print("\nper-method means over all E2 runs:")
    print(means.round(4).to_string())
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
