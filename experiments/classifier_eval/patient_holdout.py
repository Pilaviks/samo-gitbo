"""Patient-level evaluation of the safety classifier (added 5 Nov 2026).

No patient appears in both training and test data:
  for each held-out patient P (leave-one-patient-out, 3 rotations):
    - test set  = all protocols of P (about 1/3 of the data)
    - development set = the other two patients
    - 5-fold CV on the development set, grouped by run (patient, seed)
    - fit on the whole development set, score on P
Features are the 32 settings only (a one-hot for an unseen patient carries no information).
GP classifier and TabPFN train on a 1,000-point subsample (CPU cost); others use all points.

Usage: python patient_holdout.py <results.parquet> <out_dir> <tabpfn.ckpt>
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from classifier_eval import PATIENTS, SEED, load, metrics, models  # noqa: E402

warnings.filterwarnings("ignore")
MAX_TRAIN = 1000  # GP classifier and TabPFN only


def all_models(ckpt):
    from tabpfn import TabPFNClassifier
    m = models(dim=32)
    m["TabPFN v2"] = TabPFNClassifier(device="cpu", model_path=ckpt, random_state=SEED,
                                      ignore_pretraining_limits=True)
    return m


def fit_predict(name, model, Xtr, ytr, Xte):
    if name in ("GP classifier", "TabPFN v2") and len(ytr) > MAX_TRAIN:
        idx = np.random.default_rng(SEED).choice(len(ytr), MAX_TRAIN, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m = clone(model).fit(Xtr, ytr)
    return np.concatenate([m.predict_proba(Xte[i:i + 2000])[:, 1] for i in range(0, len(Xte), 2000)])


def main(path, out, ckpt):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    e2, uniq, X, y, g = load(path)
    X = X[:, :32]  # drop the patient one-hot
    pat = uniq.patient.to_numpy()
    mods = all_models(ckpt)
    test_rows, cv_rows, balance = [], [], []
    for P in PATIENTS:
        dev, te = np.where(pat != P)[0], np.where(pat == P)[0]
        balance.append({"held_out": P, "n_dev": len(dev), "n_test": len(te),
                        "unsafe_dev": y[dev].mean(), "unsafe_test": y[te].mean(),
                        "test_share": len(te) / len(y)})
        for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(X[dev], y[dev], g[dev])):
            for name, m in mods.items():
                p = fit_predict(name, m, X[dev][a], y[dev][a], X[dev][b])
                cv_rows.append({"held_out": P, "Fold": k + 1, "Model": name, **metrics(y[dev][b], p)})
            print("cv", P, k + 1, flush=True)
        for name, m in mods.items():
            t = time.time()
            p = fit_predict(name, m, X[dev], y[dev], X[te])
            np.save(out / f"lopo_proba_{P.replace('#', '')}_{name.split(' ')[0]}.npy", p)
            test_rows.append({"held_out": P, "Model": name, **metrics(y[te], p), "seconds": time.time() - t})
            print("test", P, name, round(test_rows[-1]["ROC-AUC"], 3), flush=True)
        pd.DataFrame(test_rows).to_csv(out / "lopo_test_metrics.csv", index=False)
        pd.DataFrame(cv_rows).to_csv(out / "lopo_cv5_per_fold.csv", index=False)
    pd.DataFrame(balance).to_csv(out / "lopo_class_balance.csv", index=False)
    t = pd.DataFrame(test_rows).drop(columns=["held_out", "seconds"]).groupby("Model").agg(["mean", "std"])
    t.to_csv(out / "table_lopo_test.csv")
    c = pd.DataFrame(cv_rows).drop(columns=["held_out", "Fold"]).groupby("Model").agg(["mean", "std"])
    c.to_csv(out / "table_lopo_cv5.csv")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string()); print(c.round(3).to_string()); print("LOPO DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
