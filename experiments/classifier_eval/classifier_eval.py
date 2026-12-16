"""Offline evaluation of the feasibility (safety) classifier task in E2.

Descriptive analysis added after the experiments.
It does not change the method, the runs, or any claim.

Task: given a 32-D insulin protocol x and the patient, predict whether the
simulator labels it unsafe (TBR > 0.04). Data: every unique (patient, x)
evaluated by any method in E2. Points from one BO run are near-duplicates,
so all splits are grouped by run = (patient, seed).

Parts
  1. Hold-out: GroupShuffleSplit, 80/20 of runs.
  2. 5-fold GroupKFold over runs.
  3. Small-data regime (as inside BO): for each run, train on its first n
     evaluations, test on that run's later evaluations.
  4. Online check: the P(feasible) the methods logged during the runs
     (TabPFN in SAMO-GIT-BO variants, GP in AB1) against the true label.
  5. MLP training curves (loss, train/validation accuracy per epoch).

Positive class = UNSAFE throughout.

Usage: python classifier_eval.py <results.parquet> <out_dir>
"""
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 0
PATIENTS = ["adult#001", "adult#002", "adult#003"]
GPC_MAX_TRAIN = 1500  # exact GP classification is O(n^3); subsample the training set


# ----------------------------------------------------------------------------- data
def load(path):
    d = pd.read_parquet(path)
    e2 = d[d.patient.isin(PATIENTS)].copy()
    e2["unsafe"] = (~e2.feasible).astype(int)
    e2 = e2.sort_values(["patient", "seed", "method", "iteration"])
    # Unique protocols per patient (the label is a deterministic function of
    # (patient, x): checked, no conflicting labels). Keep the first occurrence.
    uniq = e2.drop_duplicates(["patient", "x"]).copy()
    X = np.array([json.loads(s) for s in uniq.x], dtype=float)
    P = pd.get_dummies(uniq.patient).reindex(columns=PATIENTS, fill_value=0).to_numpy(float)
    uniq["group"] = uniq.patient + "_s" + uniq.seed.astype(str)
    return e2, uniq, np.hstack([X, P]), uniq.unsafe.to_numpy(), uniq.group.to_numpy()


def models(dim=35):
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Gaussian NB": GaussianNB(),
        "kNN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
        "MLP (64-32)": make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "GP classifier": GaussianProcessClassifier(ConstantKernel() * RBF(np.ones(dim)), random_state=SEED),
    }


def fit_predict(name, model, Xtr, ytr, Xte):
    m = clone(model)
    if name == "GP classifier" and len(ytr) > GPC_MAX_TRAIN:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(ytr), GPC_MAX_TRAIN, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y, yhat),
        "Balanced acc.": balanced_accuracy_score(y, yhat),
        "Precision": precision_score(y, yhat, zero_division=0),
        "Recall": recall_score(y, yhat, zero_division=0),
        "F1": f1_score(y, yhat, zero_division=0),
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
    }


# ----------------------------------------------------------------------------- parts
def holdout(X, y, g, out):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, g))
    rows, probs = [], {}
    for name, m in models().items():
        t = time.time()
        p = fit_predict(name, m, X[tr], y[tr], X[te])
        probs[name] = p
        rows.append({"Model": name, **metrics(y[te], p), "Fit+predict (s)": time.time() - t})
        print("holdout", name, round(rows[-1]["ROC-AUC"], 3), flush=True)
    res = pd.DataFrame(rows)
    info = {"train_runs": sorted(set(g[tr])), "test_runs": sorted(set(g[te])),
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "unsafe_train": float(y[tr].mean()), "unsafe_test": float(y[te].mean())}
    return res, probs, y[te], info


def cv5(X, y, g):
    rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):
        for name, m in models().items():
            p = fit_predict(name, m, X[tr], y[tr], X[te])
            rows.append({"Fold": k + 1, "Model": name, **metrics(y[te], p)})
        print("cv fold", k + 1, flush=True)
    per = pd.DataFrame(rows)
    summ = per.groupby("Model").agg(["mean", "std"])
    return per, summ


def small_data(e2, ns=(20, 40, 60, 80, 100)):
    """Per run: train on the first n evaluations, test on evaluations n..119."""
    m32 = models(dim=32)
    small = {"Logistic regression": m32["Logistic regression"],
             "kNN (k=15)": m32["kNN (k=15)"],
             "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
             "GP classifier": m32["GP classifier"]}
    rows = []
    for (meth, pat, seed), r in e2.groupby(["method", "patient", "seed"]):
        r = r.sort_values("iteration")
        Xr = np.array([json.loads(s) for s in r.x], dtype=float)
        yr = r.unsafe.to_numpy()
        for n in ns:
            ytr, yte = yr[:n], yr[n:]
            if len(set(ytr)) < 2 or len(set(yte)) < 2:
                rows.append({"method": meth, "patient": pat, "seed": seed, "n": n, "model": None, "auc": np.nan})
                continue
            for name, m in small.items():
                mm = clone(m).fit(Xr[:n], ytr)
                rows.append({"method": meth, "patient": pat, "seed": seed, "n": n, "model": name,
                             "auc": roc_auc_score(yte, mm.predict_proba(Xr[n:])[:, 1])})
    return pd.DataFrame(rows)


def online(e2):
    """Logged P(feasible) at the chosen point vs. the simulator's label."""
    rows = []
    for meth, r in e2[e2.p_feasible.notna()].groupby("method"):
        y = r.unsafe.to_numpy()
        p_unsafe = 1 - r.p_feasible.to_numpy()
        rows.append({"Method": meth, "Surrogate": "GP" if "ab1" in meth else "TabPFN",
                     "n": len(y), "Unsafe rate": y.mean(),
                     "ROC-AUC": roc_auc_score(y, p_unsafe),
                     "Mean P(feasible) | unsafe": r.p_feasible[y == 1].mean(),
                     "Mean P(feasible) | safe": r.p_feasible[y == 0].mean()})
    return pd.DataFrame(rows)


def mlp_curves(X, y, g):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, g))
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    # Use a validation split held out by group as well
    tr2, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + 1).split(Xtr, y[tr], g[tr]))
    m = MLPClassifier((64, 32), random_state=SEED, learning_rate_init=1e-3, batch_size=128)
    hist = []
    classes = np.array([0, 1])
    rng = np.random.default_rng(SEED)
    from sklearn.metrics import log_loss
    for ep in range(1, 61):
        idx = rng.permutation(tr2)
        for b in range(0, len(idx), 128):
            m.partial_fit(Xtr[idx[b:b + 128]], y[tr][idx[b:b + 128]], classes=classes)
        ptr = m.predict_proba(Xtr[tr2])[:, 1]
        pva = m.predict_proba(Xtr[va])[:, 1]
        hist.append({"epoch": ep,
                     "train_loss": log_loss(y[tr][tr2], ptr, labels=classes),
                     "val_loss": log_loss(y[tr][va], pva, labels=classes),
                     "train_acc": accuracy_score(y[tr][tr2], ptr >= .5),
                     "val_acc": accuracy_score(y[tr][va], pva >= .5),
                     "val_auc": roc_auc_score(y[tr][va], pva)})
    return pd.DataFrame(hist)


# ----------------------------------------------------------------------------- figures
def fig_roc(probs, yte, out):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for name, p in probs.items():
        f, t, _ = roc_curve(yte, p)
        ax.plot(f, t, lw=1.4, label=f"{name} ({roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate (unsafe)")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(out / "roc_holdout.png", dpi=300); plt.close(fig)


def fig_cm(yte, p, name, out):
    cm = confusion_matrix(yte, (p >= .5).astype(int))
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Safe", "Unsafe"]); ax.set_yticks([0, 1], ["Safe", "Unsafe"])
    ax.set(xlabel="Predicted", ylabel="Actual")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=300); plt.close(fig)
    return cm


def fig_small(sd, out):
    s = sd.dropna(subset=["model"]).groupby(["model", "n"]).auc.agg(["mean", "sem", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for name, r in s.groupby("model"):
        ax.errorbar(r.n, r["mean"], yerr=r["sem"], marker="o", ms=3, lw=1.3, capsize=2, label=name)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set(xlabel="Training points from the same run (n)", ylabel="ROC-AUC on later points")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "auc_vs_n.png", dpi=300); plt.close(fig)
    return s


def fig_mlp(h, out):
    best = int(h.loc[h.val_loss.idxmin(), "epoch"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax in (a, b):
        ax.axvline(best, color="grey", ls="--", lw=0.9)
    a.text(best + 1, 0.6, f"early stop\n(epoch {best})", fontsize=7, color="grey")
    a.plot(h.epoch, h.train_loss, label="Train"); a.plot(h.epoch, h.val_loss, label="Validation")
    a.set(xlabel="Epoch", ylabel="Log loss"); a.legend(frameon=False, fontsize=8)
    b.plot(h.epoch, h.train_acc, label="Train"); b.plot(h.epoch, h.val_acc, label="Validation")
    b.set(xlabel="Epoch", ylabel="Accuracy"); b.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "mlp_training_curves.png", dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(path, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    e2, uniq, X, y, g = load(path)
    print(f"unique protocols {len(y)}, unsafe {y.mean():.3f}, runs {len(set(g))}", flush=True)
    uniq[["patient", "seed", "method", "iteration", "x", "f1", "f2", "c", "unsafe"]].to_csv(out / "e2_protocols_labelled.csv", index=False)

    if (out / "cv5_summary.csv").exists() and "--resume" in sys.argv:
        return resume(e2, X, y, g, out)
    ho, probs, yte, info = holdout(X, y, g, out)
    ho.to_csv(out / "holdout_metrics.csv", index=False)
    json.dump(info, open(out / "holdout_split.json", "w"), indent=1)
    fig_roc(probs, yte, out)
    best = ho.sort_values("ROC-AUC").iloc[-1].Model
    cm = fig_cm(yte, probs[best], best, out)

    per, summ = cv5(X, y, g)
    per.to_csv(out / "cv5_per_fold.csv", index=False)
    summ.to_csv(out / "cv5_summary.csv")

    on = online(e2); on.to_csv(out / "online_logged_pfeasible.csv", index=False)
    sd = small_data(e2); sd.to_csv(out / "auc_vs_n_per_run.csv", index=False)
    s = fig_small(sd, out); s.to_csv(out / "auc_vs_n_summary.csv", index=False)
    h = mlp_curves(X, y, g); h.to_csv(out / "mlp_training_history.csv", index=False); fig_mlp(h, out)

    json.dump({"n_unique": int(len(y)), "unsafe_rate": float(y.mean()), "best_holdout": best,
               "confusion_matrix_best": cm.tolist()}, open(out / "summary.json", "w"), indent=1)
    print(ho.round(3).to_string()); print(summ.round(3).to_string()); print(on.round(3).to_string())
    print(s.round(3).to_string())


def resume(e2, X, y, g, out):
    """Re-run only the parts after the CV (used after a crash in small_data)."""
    sd = small_data(e2); sd.to_csv(out / "auc_vs_n_per_run.csv", index=False)
    s = fig_small(sd, out); s.to_csv(out / "auc_vs_n_summary.csv", index=False)
    h = mlp_curves(X, y, g); h.to_csv(out / "mlp_training_history.csv", index=False); fig_mlp(h, out)
    print(s.round(3).to_string()); print("RESUME DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
