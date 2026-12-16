"""Merge the classical and TabPFN results into final tables and figures.

Usage: python make_figures.py <results.parquet> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
from classifier_eval import SEED, fig_cm, load, models, fit_predict  # noqa: E402

path, out = sys.argv[1], Path(sys.argv[2])
e2, uniq, X, y, g = load(path)
TAB = "TabPFN v2 (1000 train pts)"

# Tables -----------------------------------------------------------------------
ho = pd.concat([pd.read_csv(out / "holdout_metrics.csv"), pd.read_csv(out / "holdout_metrics_tabpfn.csv")])
ho.to_csv(out / "table_holdout.csv", index=False)
cv = pd.concat([pd.read_csv(out / "cv5_per_fold.csv"), pd.read_csv(out / "cv5_per_fold_tabpfn.csv")])
cv.to_csv(out / "cv5_per_fold_all.csv", index=False)
cvs = cv.drop(columns="Fold").groupby("Model").agg(["mean", "std"])
cvs.to_csv(out / "table_cv5.csv")
sd = pd.concat([pd.read_csv(out / "auc_vs_n_per_run.csv").dropna(subset=["model"]),
                pd.read_csv(out / "auc_vs_n_per_run_tabpfn.csv")])
sds = sd.groupby(["model", "n"]).auc.agg(["mean", "sem", "count"]).reset_index()
sds.to_csv(out / "table_auc_vs_n.csv", index=False)

# ROC (hold-out) with TabPFN: recompute classical probabilities (deterministic seeds)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, g))
probs = {}
for name, m in models().items():
    if name == "GP classifier":
        continue  # slow; its curve is the one from the main run's figure (AUC 0.957)
    probs[name] = fit_predict(name, m, X[tr], y[tr], X[te])
probs["TabPFN v2"] = np.load(out / "holdout_proba_tabpfn.npy")
fig, ax = plt.subplots(figsize=(4.2, 3.8))
for name, p in probs.items():
    f, t, _ = roc_curve(y[te], p)
    ax.plot(f, t, lw=2.0 if "TabPFN" in name else 1.2, color="k" if "TabPFN" in name else None,
            label=f"{name} ({roc_auc_score(y[te], p):.3f})")
ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
ax.set(xlabel="False positive rate", ylabel="True positive rate (unsafe)")
ax.legend(fontsize=7, loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(out / "roc_holdout.png", dpi=300); plt.close(fig)

# Confusion matrix for TabPFN (the classifier our method uses)
cm = fig_cm(y[te], probs["TabPFN v2"], "TabPFN v2", out)

# AUC vs n with TabPFN
fig, ax = plt.subplots(figsize=(4.4, 3.2))
for name, r in sds.groupby("model"):
    tab = "TabPFN" in name
    ax.errorbar(r.n, r["mean"], yerr=r["sem"], marker="o", ms=3, capsize=2,
                lw=2.0 if tab else 1.2, color="k" if tab else None, label=name, zorder=3 if tab else 2)
ax.axhline(0.5, color="grey", ls=":", lw=0.8)
ax.set(xlabel="Training points from the same run (n)", ylabel="ROC-AUC on the run's later points")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(out / "auc_vs_n.png", dpi=300); plt.close(fig)

pd.set_option("display.width", 250)
print(ho.round(3).to_string()); print(cvs.round(3).to_string()); print(cm)
