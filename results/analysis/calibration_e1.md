# Calibration at proposal time — E1

Pairs (p_feasible of the chosen point, c <= 0.04), iterations >= 20. ECE over 10 equal-width bins. `brier_const` is the Brier score of always predicting the base rate; a model is useful only below it. `mean_p_infeasible` / `min_p_infeasible`: the probability the model gave the points that turned out unsafe (did it see them coming?). `brier_per_run`: mean ± sd over runs (patient × seed).

Iterations with the fallback (no p_feasible): samo-gitbo 964, samo-gitbo-s1 963.

Caveat: these are the chosen points, so P(feasible) is concentrated near 1.

## Summary

| method | surrogate | patient | n | n_infeasible | base_rate | mean_p | brier | brier_const | ece | mean_p_infeasible | min_p_infeasible | brier_per_run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| samo-gitbo | TabPFN | c2dtlz2 D=100 | 485 | 75 | 0.845 | 0.912 | 0.119 | 0.131 | 0.067 | 0.834 | 0.500 | 0.1195 ± 0.0212 |
| samo-gitbo | TabPFN | c2dtlz2 D=30 | 487 | 69 | 0.858 | 0.923 | 0.117 | 0.122 | 0.070 | 0.873 | 0.565 | 0.1171 ± 0.0171 |
| samo-gitbo | TabPFN | c2dtlz2s D=100 | 32 | 26 | 0.188 | 0.612 | 0.369 | 0.152 | 0.424 | 0.626 | 0.506 | 0.3155 ± 0.0635 |
| samo-gitbo-s1 | TabPFN | c2dtlz2s D=100 | 20 | 20 | 0.000 | 0.609 | 0.381 | 0.000 | 0.609 | 0.609 | 0.506 | 0.3774 ± 0.0891 |
| samo-gitbo | TabPFN | c2dtlz2s D=30 | 32 | 28 | 0.125 | 0.632 | 0.397 | 0.109 | 0.507 | 0.640 | 0.500 | 0.3579 ± 0.1087 |
| samo-gitbo-s1 | TabPFN | c2dtlz2s D=30 | 17 | 17 | 0.000 | 0.582 | 0.346 | 0.000 | 0.582 | 0.582 | 0.501 | 0.3262 ± 0.0599 |
