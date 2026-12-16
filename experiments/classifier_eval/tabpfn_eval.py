"""TabPFN part of the offline safety-classifier evaluation (see classifier_eval.py).

TabPFN v2 is the classifier used inside SAMO-GIT-BO (A2). It is run on CPU here,
so the hold-out and CV training sets are subsampled to TABPFN_MAX_TRAIN points
(still far more than the 20-120 points it sees inside a BO run). The small-data
regime (n = 20..100 per run) uses no subsampling.

Usage: python tabpfn_eval.py <results.parquet> <out_dir> <checkpoint.ckpt>
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).parent))
from classifier_eval import SEED, load, metrics  # noqa: E402

warnings.filterwarnings("ignore")
TABPFN_MAX_TRAIN = 1000


def tabpfn(ckpt):
    return TabPFNClassifier(device="cpu", model_path=ckpt, random_state=SEED,
                            ignore_pretraining_limits=True)


def fit_predict(ckpt, Xtr, ytr, Xte):
    if len(ytr) > TABPFN_MAX_TRAIN:
        idx = np.random.default_rng(SEED).choice(len(ytr), TABPFN_MAX_TRAIN, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m = tabpfn(ckpt).fit(Xtr, ytr)
    return np.concatenate([m.predict_proba(Xte[i:i + 2000])[:, 1] for i in range(0, len(Xte), 2000)])


def main(path, out, ckpt):
    out = Path(out)
    e2, uniq, X, y, g = load(path)
    name = f"TabPFN v2 ({TABPFN_MAX_TRAIN} train pts)"

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, g))
    t = time.time()
    p = fit_predict(ckpt, X[tr], y[tr], X[te])
    pd.DataFrame([{"Model": name, **metrics(y[te], p), "Fit+predict (s)": time.time() - t}]) \
        .to_csv(out / "holdout_metrics_tabpfn.csv", index=False)
    np.save(out / "holdout_proba_tabpfn.npy", p)
    print("holdout TabPFN", round(roc_auc_score(y[te], p), 3), flush=True)

    rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):
        rows.append({"Fold": k + 1, "Model": name, **metrics(y[te], fit_predict(ckpt, X[tr], y[tr], X[te]))})
        print("cv fold", k + 1, flush=True)
    pd.DataFrame(rows).to_csv(out / "cv5_per_fold_tabpfn.csv", index=False)

    import json
    rows = []
    for (meth, pat, seed), r in e2.groupby(["method", "patient", "seed"]):
        r = r.sort_values("iteration")
        Xr = np.array([json.loads(s) for s in r.x], dtype=float)
        yr = r.unsafe.to_numpy()
        for n in (20, 40, 60, 80, 100):
            if len(set(yr[:n])) < 2 or len(set(yr[n:])) < 2:
                continue
            m = tabpfn(ckpt).fit(Xr[:n], yr[:n])
            rows.append({"method": meth, "patient": pat, "seed": seed, "n": n, "model": "TabPFN v2",
                         "auc": roc_auc_score(yr[n:], m.predict_proba(Xr[n:])[:, 1])})
        print("small", meth, pat, seed, flush=True)
    pd.DataFrame(rows).to_csv(out / "auc_vs_n_per_run_tabpfn.csv", index=False)
    print("TABPFN DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
