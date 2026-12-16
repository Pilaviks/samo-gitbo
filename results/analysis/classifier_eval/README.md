# Offline evaluation of the safety classifier (A2), E2

Descriptive analysis added on 5 Nov 2026, after the experiments.
It changes no method, run, setting or claim. Scripts: `experiments/classifier_eval/`.

## Task and data

- Predict whether an insulin protocol is **unsafe** (simulator TBR > 0.04) from its 32 settings
  plus the patient (one-hot). Positive class = unsafe.
- Data: every unique (patient, protocol) evaluated by any method in E2 (`results.parquet`):
  **19,471 protocols, 7.5% unsafe**, from 15 runs (3 patients × seeds 0–4). The label is a
  deterministic function of (patient, x) under scenario v2 (checked: no conflicting labels).
  Exported as `e2_protocols_labelled.csv`.
- Points inside one BO run are near-duplicates, so **every split is grouped by run
  (patient, seed)**: test runs are never seen in training.

## Evaluation protocols

1. **Hold-out 80/20 by run** (GroupShuffleSplit, seed 0): 12 train runs (15,457 protocols),
   3 test runs (4,014 protocols; adult#001 s1, adult#002 s1, adult#002 s3). `table_holdout.csv`.
2. **5-fold CV grouped by run** (GroupKFold, 3 runs per fold). `table_cv5.csv`, `cv5_per_fold_all.csv`.
3. **Small-data regime, as inside BO**: for each of the 189 E2 runs, train on its first
   n = 20…100 evaluations and score its later evaluations (runs where either part has one class
   are skipped; counts in the table). `table_auc_vs_n.csv`, `auc_vs_n.png`.
4. **Online check**: the P(feasible) each SAMO variant logged during its runs vs. the label.
   `online_logged_pfeasible.csv`.
5. **MLP training curves** (loss and accuracy per epoch, group-held-out validation).
   `mlp_training_curves.png`.
6. **Patient-level evaluation (leave-one-patient-out), added 5 Nov.**
   No patient appears in both training and test data. For each patient P: test set = all of P's
   protocols (about 1/3 of the data); development set = the other two patients; 5-fold CV on the
   development set grouped by run; then fit on the whole development set and score on P.
   Features are the 32 settings only (a patient one-hot carries no information for an unseen
   patient). GPC and TabPFN train on a 1,000-point subsample. Outputs in `lopo/`.
   With 3 patients, 5-fold CV split *by patient* is not possible, hence this dev/test design.

Model settings: scaled inputs for LR/kNN/MLP; class-balanced weights for LR and RF; kNN k = 15
distance-weighted; MLP 64-32, Adam, early stopping; RF 300 trees; GP classifier with an ARD RBF
kernel trained on a 1,500-point subsample (exact GPC is O(n³)); **TabPFN v2** (the checkpoint used
in our method, `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, tabpfn 9.0.0) on CPU with a
1,000-point training subsample. Threshold 0.5 for the threshold metrics.

## Results

5-fold grouped CV, mean ± std:

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| Random forest | **0.964 ± 0.021** | **0.781** | 0.621 | 0.521 | **0.803** | **0.953** |
| MLP (64-32) | 0.951 ± 0.018 | 0.749 | **0.636** | 0.660 | 0.652 | 0.940 |
| TabPFN v2 (1,000 pts) | 0.942 ± 0.043 | 0.722 | 0.597 | 0.592 | 0.713 | 0.927 |
| GP classifier (1,500 pts) | 0.938 ± 0.046 | 0.697 | 0.604 | 0.630 | 0.660 | 0.924 |
| Gaussian NB | 0.903 ± 0.014 | 0.623 | 0.515 | 0.690 | 0.422 | 0.903 |
| Logistic regression | 0.885 ± 0.019 | 0.616 | 0.360 | **0.791** | 0.241 | 0.783 |
| kNN (k = 15) | 0.798 ± 0.048 | 0.420 | 0.007 | 0.004 | 0.486 | 0.925 |

Hold-out ROC-AUC: TabPFN 0.981, RF 0.971, GPC 0.957, MLP 0.944, LR 0.892, NB 0.891, kNN 0.814.
TabPFN hold-out confusion matrix (rows actual safe/unsafe, cols predicted):
[[3728, 58], [81, 147]] — recall 0.645, precision 0.717.

Small-data regime, ROC-AUC mean over runs (n = 20 / 40 / 60 / 80 / 100):

| Model | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|
| **TabPFN v2** | **0.804** | **0.875** | **0.911** | **0.940** | **0.942** |
| Random forest | 0.784 | 0.845 | 0.880 | 0.893 | 0.923 |
| Logistic regression | 0.763 | 0.821 | 0.848 | 0.845 | 0.864 |
| GP classifier | 0.715 | 0.771 | 0.794 | 0.796 | 0.893 |
| kNN (k = 15) | 0.741 | 0.710 | 0.713 | 0.736 | 0.734 |

Online (logged during the runs, chosen points only): TabPFN ROC-AUC 0.80–0.89 across SAMO
variants; mean P(feasible) given to points that turned out unsafe = 0.84–0.95 (0.88 for
samo-gitbo-s1), vs 0.97–0.99 for safe points. GP (AB1): 0.78–0.86.

### Patient-level results (3 held-out patients, mean ± std over patients)

Class balance: unsafe share 9.4% (adult#001), 5.3% (adult#002), 7.9% (adult#003)
(`lopo/lopo_class_balance.csv`).

| Model | ROC-AUC | PR-AUC | Balanced acc. | Recall (unsafe) | Precision |
|---|---|---|---|---|---|
| MLP (64-32) | **0.943 ± 0.030** | 0.694 ± 0.021 | **0.821 ± 0.069** | 0.672 ± 0.145 | 0.646 ± 0.083 |
| TabPFN v2 (1,000 pts) | 0.941 ± 0.036 | **0.730 ± 0.063** | 0.779 ± 0.078 | 0.576 ± 0.174 | **0.762 ± 0.206** |
| Random forest | 0.936 ± 0.032 | 0.691 ± 0.111 | 0.784 ± 0.038 | 0.590 ± 0.089 | 0.709 ± 0.195 |
| GP classifier (1,000 pts) | 0.915 ± 0.041 | 0.623 ± 0.088 | 0.761 ± 0.047 | 0.547 ± 0.101 | 0.656 ± 0.153 |
| Gaussian NB | 0.889 ± 0.018 | 0.580 ± 0.093 | 0.791 ± 0.033 | 0.682 ± 0.040 | 0.364 ± 0.120 |
| Logistic regression | 0.871 ± 0.041 | 0.581 ± 0.061 | 0.777 ± 0.039 | **0.797 ± 0.055** | 0.211 ± 0.039 |
| kNN (k = 15) | 0.839 ± 0.023 | 0.542 ± 0.116 | 0.723 ± 0.027 | 0.461 ± 0.060 | 0.724 ± 0.189 |

5-fold CV on the development sets (15 folds): RF 0.952 ± 0.032, MLP 0.941, TabPFN 0.939,
GPC 0.925, NB 0.903, LR 0.882, kNN 0.784 (`lopo/table_lopo_cv5_pretty.csv`).
Pooled over the three held-out patients (`lopo/roc_lopo.png`): MLP 0.941, RF 0.931,
TabPFN 0.919, GPC 0.910. Pooled AUC is below the per-patient mean for TabPFN because its
scores are on different scales for different patients. TabPFN pooled confusion matrix
(`lopo/confusion_matrix_lopo_tabpfn.png`): [[17691, 316], [665, 799]], recall 0.546.

The ranking is stable when the patient is unseen: MLP, TabPFN and RF are within 0.01 AUC;
GPC, NB, LR, kNN are behind. Performance varies by patient (TabPFN 0.90 / 0.97 / 0.95),
so generalisation to a new patient is the main source of uncertainty.

## Reading

- Unsafe protocols are predictable (ROC-AUC up to 0.96 with many points; 0.94 for an unseen
  patient), but at threshold 0.5 the best models catch only 52–67% of them: a classifier-based safety term reduces unsafe
  evaluations but cannot remove them.
- **In the regime BO actually uses (20–100 points per run), TabPFN is the best classifier at
  every n**, ahead of RF and well ahead of the GP classifier. With thousands of points it is
  comparable to the GP classifier and below RF/MLP (it was capped at 1,000 points on CPU).
  This supports TabPFN as the feasibility model; it does not contradict the AB1 result, which
  concerns the whole BO loop (GP surrogate + GP feasibility), not classification alone.
- Accuracy is misleading at 7.5% positives: kNN reaches 92.5% accuracy while flagging almost
  no unsafe protocol.
- The logged probabilities are overconfident (unsafe points still get P(feasible) ≈ 0.88 on
  average for samo-gitbo-s1), consistent with `calibration.md`.
- MLP training curves: validation loss is lowest at epoch 6 and rises after (overfitting);
  early stopping is used in the evaluated MLP.

## Caveats

- The data are the protocols BO methods chose to try, not uniform samples of the 32-D box;
  conclusions apply to that population.
- Only 3 virtual patients: the patient-level estimates have n = 3 and wide spread.
- All data come from the simglucose simulator (UVA/Padova adult cohort), not from real patients.
- Labels hold for scenario v2 (training scenario); the robustness check shows some protocols
  change label on other scenario seeds.
- TabPFN and GPC were trained on subsamples in protocols 1–2; protocol 3 uses no subsampling.
