# Calibration at proposal time — E2

Pairs (p_feasible of the chosen point, c <= 0.04), iterations >= 20. ECE over 10 equal-width bins. `brier_const` is the Brier score of always predicting the base rate; a model is useful only below it. `mean_p_infeasible` / `min_p_infeasible`: the probability the model gave the points that turned out unsafe (did it see them coming?). `brier_per_run`: mean ± sd over runs (patient × seed).

Iterations with the fallback (no p_feasible): samo-gitbo 1, samo-gitbo-v1-perobj 1.

Caveat: these are the chosen points, so P(feasible) is concentrated near 1.

## Summary

| method | surrogate | patient | n | n_infeasible | base_rate | mean_p | brier | brier_const | ece | mean_p_infeasible | min_p_infeasible | brier_per_run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| samo-gitbo | TabPFN | adult#001 | 499 | 12 | 0.976 | 0.987 | 0.023 | 0.023 | 0.016 | 0.958 | 0.881 | 0.0235 ± 0.0287 |
| samo-gitbo-ab1-gp | GP | adult#001 | 500 | 6 | 0.988 | 0.999 | 0.012 | 0.012 | 0.011 | 0.999 | 0.993 | 0.0120 ± 0.0164 |
| samo-gitbo-ab1-gp-s1 | GP | adult#001 | 300 | 12 | 0.960 | 0.993 | 0.039 | 0.038 | 0.034 | 0.987 | 0.950 | 0.0392 ± 0.0386 |
| samo-gitbo-ab2-nofilter | TabPFN | adult#001 | 500 | 11 | 0.978 | 0.983 | 0.022 | 0.022 | 0.017 | 0.944 | 0.763 | 0.0222 ± 0.0337 |
| samo-gitbo-ab2-nofilter-s1 | TabPFN | adult#001 | 500 | 32 | 0.936 | 0.954 | 0.050 | 0.060 | 0.024 | 0.811 | 0.446 | 0.0503 ± 0.0248 |
| samo-gitbo-s1 | TabPFN | adult#001 | 500 | 23 | 0.954 | 0.964 | 0.042 | 0.044 | 0.017 | 0.897 | 0.726 | 0.0416 ± 0.0198 |
| samo-gitbo-v1-perobj | TabPFN | adult#001 | 499 | 10 | 0.980 | 0.987 | 0.021 | 0.020 | 0.018 | 0.977 | 0.954 | 0.0209 ± 0.0109 |
| samo-gitbo-v1-perobj-s1 | TabPFN | adult#001 | 500 | 29 | 0.942 | 0.956 | 0.048 | 0.055 | 0.015 | 0.849 | 0.551 | 0.0477 ± 0.0183 |
| samo-gitbo | TabPFN | adult#002 | 500 | 1 | 0.998 | 0.993 | 0.003 | 0.002 | 0.005 | 1.000 | 1.000 | 0.0026 ± 0.0043 |
| samo-gitbo-ab1-gp | GP | adult#002 | 500 | 0 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | – | – | 0.0000 ± 0.0000 |
| samo-gitbo-ab1-gp-s1 | GP | adult#002 | 400 | 13 | 0.968 | 0.995 | 0.031 | 0.031 | 0.028 | 0.978 | 0.891 | 0.0313 ± 0.0139 |
| samo-gitbo-ab2-nofilter | TabPFN | adult#002 | 500 | 2 | 0.996 | 0.990 | 0.005 | 0.004 | 0.006 | 0.974 | 0.964 | 0.0046 ± 0.0090 |
| samo-gitbo-ab2-nofilter-s1 | TabPFN | adult#002 | 500 | 24 | 0.952 | 0.967 | 0.036 | 0.046 | 0.017 | 0.822 | 0.309 | 0.0356 ± 0.0113 |
| samo-gitbo-s1 | TabPFN | adult#002 | 500 | 23 | 0.954 | 0.968 | 0.036 | 0.044 | 0.014 | 0.850 | 0.546 | 0.0358 ± 0.0067 |
| samo-gitbo-v1-perobj | TabPFN | adult#002 | 500 | 1 | 0.998 | 0.990 | 0.003 | 0.002 | 0.008 | 0.969 | 0.969 | 0.0027 ± 0.0046 |
| samo-gitbo-v1-perobj-s1 | TabPFN | adult#002 | 500 | 24 | 0.952 | 0.967 | 0.038 | 0.046 | 0.015 | 0.863 | 0.562 | 0.0384 ± 0.0155 |
| samo-gitbo | TabPFN | adult#003 | 500 | 1 | 0.998 | 0.990 | 0.003 | 0.002 | 0.008 | 0.855 | 0.855 | 0.0026 ± 0.0032 |
| samo-gitbo-ab1-gp | GP | adult#003 | 500 | 0 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | – | – | 0.0000 ± 0.0000 |
| samo-gitbo-ab1-gp-s1 | GP | adult#003 | 200 | 3 | 0.985 | 0.997 | 0.015 | 0.015 | 0.012 | 0.997 | 0.991 | 0.0150 ± 0.0070 |
| samo-gitbo-ab2-nofilter | TabPFN | adult#003 | 500 | 1 | 0.998 | 0.988 | 0.003 | 0.002 | 0.010 | 0.968 | 0.968 | 0.0033 ± 0.0039 |
| samo-gitbo-ab2-nofilter-s1 | TabPFN | adult#003 | 500 | 25 | 0.950 | 0.966 | 0.042 | 0.048 | 0.017 | 0.881 | 0.445 | 0.0418 ± 0.0157 |
| samo-gitbo-s1 | TabPFN | adult#003 | 500 | 21 | 0.958 | 0.973 | 0.036 | 0.040 | 0.017 | 0.894 | 0.524 | 0.0359 ± 0.0074 |
| samo-gitbo-v1-perobj | TabPFN | adult#003 | 500 | 2 | 0.996 | 0.989 | 0.004 | 0.004 | 0.008 | 0.827 | 0.733 | 0.0038 ± 0.0052 |
| samo-gitbo-v1-perobj-s1 | TabPFN | adult#003 | 500 | 17 | 0.966 | 0.971 | 0.029 | 0.033 | 0.006 | 0.887 | 0.655 | 0.0290 ± 0.0190 |
| samo-gitbo | TabPFN | all | 1499 | 14 | 0.991 | 0.990 | 0.010 | 0.009 | 0.004 | 0.954 | 0.855 | 0.0095 ± 0.0186 |
| samo-gitbo-ab1-gp | GP | all | 1500 | 6 | 0.996 | 1.000 | 0.004 | 0.004 | 0.004 | 0.999 | 0.993 | 0.0040 ± 0.0105 |
| samo-gitbo-ab1-gp-s1 | GP | all | 900 | 28 | 0.969 | 0.995 | 0.030 | 0.030 | 0.026 | 0.984 | 0.891 | 0.0303 ± 0.0232 |
| samo-gitbo-ab2-nofilter | TabPFN | all | 1500 | 14 | 0.991 | 0.987 | 0.010 | 0.009 | 0.006 | 0.950 | 0.763 | 0.0100 ± 0.0208 |
| samo-gitbo-ab2-nofilter-s1 | TabPFN | all | 1500 | 81 | 0.946 | 0.962 | 0.043 | 0.051 | 0.016 | 0.836 | 0.309 | 0.0426 ± 0.0179 |
| samo-gitbo-s1 | TabPFN | all | 1500 | 67 | 0.955 | 0.969 | 0.038 | 0.043 | 0.013 | 0.880 | 0.524 | 0.0378 ± 0.0122 |
| samo-gitbo-v1-perobj | TabPFN | all | 1499 | 13 | 0.991 | 0.988 | 0.009 | 0.009 | 0.004 | 0.953 | 0.733 | 0.0091 ± 0.0110 |
| samo-gitbo-v1-perobj-s1 | TabPFN | all | 1500 | 70 | 0.953 | 0.965 | 0.038 | 0.044 | 0.012 | 0.863 | 0.551 | 0.0384 ± 0.0181 |
