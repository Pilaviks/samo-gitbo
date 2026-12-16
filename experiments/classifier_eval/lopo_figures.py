"""Figures and tables for the patient-level (leave-one-patient-out) evaluation.

Pools the held-out-patient predictions saved by patient_holdout.py (each protocol is
scored once, by models that never saw its patient) and draws the ROC curves and the
TabPFN confusion matrix. Writes table_lopo_test_pretty.csv / table_lopo_cv5_pretty.csv.

Usage: python lopo_figures.py <results.parquet> <out_lopo_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).parent))
from classifier_eval import PATIENTS, load  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9})
COLS = ["ROC-AUC", "PR-AUC", "Balanced acc.", "Recall", "Precision", "F1", "Accuracy"]
FILE = {"Logistic regression": "Logistic", "Gaussian NB": "Gaussian", "kNN (k=15)": "kNN",
        "MLP (64-32)": "MLP", "Random forest": "Random", "GP classifier": "GP", "TabPFN v2": "TabPFN"}


def pretty(csv, dst):
    d = pd.read_csv(csv)
    m = d.groupby("Model")[COLS].agg(["mean", "std"])
    t = pd.DataFrame({c: m[(c, "mean")].map("{:.3f}".format) + " ± " + m[(c, "std")].map("{:.3f}".format)
                      for c in COLS})
    t = t.loc[m[("ROC-AUC", "mean")].sort_values(ascending=False).index]
    t.to_csv(dst)
    return t


def main(path, out):
    out = Path(out)
    _, uniq, _, y, _ = load(path)
    pat = uniq.patient.to_numpy()
    yp = np.concatenate([y[pat == P] for P in PATIENTS])
    probs = {name: np.concatenate([np.load(out / f"lopo_proba_{P.replace('#', '')}_{f}.npy") for P in PATIENTS])
             for name, f in FILE.items()}

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for name, p in sorted(probs.items(), key=lambda kv: -roc_auc_score(yp, kv[1])):
        f, t, _ = roc_curve(yp, p)
        ax.plot(f, t, lw=1.2, label=f"{name} ({roc_auc_score(yp, p):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate (unsafe)")
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(out / "roc_lopo.png", dpi=300); plt.close(fig)

    cm = confusion_matrix(yp, (probs["TabPFN v2"] >= .5).astype(int))
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["Safe", "Unsafe"]); ax.set_yticks([0, 1], ["Safe", "Unsafe"])
    ax.set(xlabel="Predicted", ylabel="Actual")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix_lopo_tabpfn.png", dpi=300); plt.close(fig)

    pooled = pd.DataFrame([{"Model": n, "pooled ROC-AUC": roc_auc_score(yp, p)} for n, p in probs.items()])
    pooled.sort_values("pooled ROC-AUC", ascending=False).to_csv(out / "lopo_pooled_auc.csv", index=False)
    print(pretty(out / "lopo_test_metrics.csv", out / "table_lopo_test_pretty.csv").to_string())
    print(pretty(out / "lopo_cv5_per_fold.csv", out / "table_lopo_cv5_pretty.csv").to_string())
    print(pooled.round(3).to_string()); print("TabPFN pooled CM", cm.tolist())


if __name__ == "__main__":
    main(*sys.argv[1:3])
