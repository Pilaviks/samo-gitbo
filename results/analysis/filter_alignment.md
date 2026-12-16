# Filter rate, fallback rate and subspace alignment

Iterations >= 20. `filtered_frac`: per run, the mean over iterations of filtered / n_candidates, then mean ± sd over runs. `fallbacks`: iterations where nothing passed the filter, summed over runs, out of `iterations`. `align`: the stacked subspace's alignment with the constraint's top gradient direction (1 = the constraint direction lies inside the objective subspace); `align_last10`: over the last 10 iterations only. `align_f1` / `align_f2`: V1, one subspace per objective. gitbo-scalarized logs the alignment of its single-objective subspace against the same TabPFN constraint gradients; it has no filter.

## Summary

| group | method | patient | runs | filtered_frac | fallbacks | iterations | align | align_last10 | align_f1 | align_f2 |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 c2dtlz2 D=100 | samo-gitbo | all | 5 | 0.433 ± 0.052 | 15 | 500 | 0.281 ± 0.093 | 0.269 ± 0.096 | – | – |
| E1 c2dtlz2 D=30 | samo-gitbo | all | 5 | 0.372 ± 0.028 | 13 | 500 | 0.798 ± 0.056 | 0.862 ± 0.210 | – | – |
| E1 c2dtlz2s D=100 | gitbo-scalarized | all | 5 | – | – | 500 | 0.589 ± 0.034 | 0.718 ± 0.044 | – | – |
| E1 c2dtlz2s D=100 | gitbo-scalarized-s1 | all | 5 | – | – | 500 | 0.631 ± 0.038 | 0.781 ± 0.096 | – | – |
| E1 c2dtlz2s D=100 | samo-gitbo | all | 5 | 0.991 ± 0.014 | 468 | 500 | 0.464 ± 0.153 | 0.437 ± 0.194 | – | – |
| E1 c2dtlz2s D=100 | samo-gitbo-s1 | all | 5 | 0.999 ± 0.001 | 480 | 500 | 0.397 ± 0.106 | 0.517 ± 0.166 | – | – |
| E1 c2dtlz2s D=30 | gitbo-scalarized | all | 5 | – | – | 500 | 0.821 ± 0.048 | 0.923 ± 0.041 | – | – |
| E1 c2dtlz2s D=30 | gitbo-scalarized-s1 | all | 5 | – | – | 500 | 0.894 ± 0.049 | 0.812 ± 0.187 | – | – |
| E1 c2dtlz2s D=30 | samo-gitbo | all | 5 | 0.997 ± 0.005 | 468 | 500 | 0.774 ± 0.072 | 0.761 ± 0.061 | – | – |
| E1 c2dtlz2s D=30 | samo-gitbo-s1 | all | 5 | 1.000 ± 0.000 | 483 | 500 | 0.757 ± 0.118 | 0.772 ± 0.110 | – | – |
| E2 | gitbo-scalarized | adult#001 | 5 | – | – | 500 | 0.982 ± 0.012 | 0.992 ± 0.006 | – | – |
| E2 | gitbo-scalarized-s1 | adult#001 | 5 | – | – | 500 | 0.995 ± 0.003 | 0.999 ± 0.001 | – | – |
| E2 | samo-gitbo | adult#001 | 5 | 0.061 ± 0.068 | 1 | 500 | 0.977 ± 0.009 | 0.983 ± 0.015 | – | – |
| E2 | samo-gitbo-ab1-gp | adult#001 | 5 | 0.078 ± 0.086 | 0 | 500 | 0.945 ± 0.032 | 0.955 ± 0.045 | – | – |
| E2 | samo-gitbo-ab1-gp-s1 | adult#001 | 3 | 0.498 ± 0.159 | 0 | 300 | 0.986 ± 0.011 | 0.981 ± 0.015 | – | – |
| E2 | samo-gitbo-ab2-nofilter | adult#001 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.974 ± 0.026 | 0.978 ± 0.016 | – | – |
| E2 | samo-gitbo-ab2-nofilter-s1 | adult#001 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.994 ± 0.004 | 0.991 ± 0.008 | – | – |
| E2 | samo-gitbo-s1 | adult#001 | 5 | 0.418 ± 0.115 | 0 | 500 | 0.992 ± 0.006 | 0.990 ± 0.007 | – | – |
| E2 | samo-gitbo-v1-perobj | adult#001 | 5 | 0.034 ± 0.033 | 1 | 500 | – | – | 0.973 ± 0.014 | 0.986 ± 0.015 |
| E2 | samo-gitbo-v1-perobj-s1 | adult#001 | 5 | 0.369 ± 0.145 | 0 | 500 | – | – | 0.981 ± 0.019 | 0.997 ± 0.004 |
| E2 | gitbo-scalarized | adult#002 | 5 | – | – | 500 | 0.966 ± 0.033 | 0.973 ± 0.052 | – | – |
| E2 | gitbo-scalarized-s1 | adult#002 | 5 | – | – | 500 | 0.995 ± 0.006 | 0.999 ± 0.001 | – | – |
| E2 | samo-gitbo | adult#002 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.895 ± 0.170 | 0.912 ± 0.152 | – | – |
| E2 | samo-gitbo-ab1-gp | adult#002 | 5 | 0.009 ± 0.008 | 0 | 500 | 0.858 ± 0.203 | 0.769 ± 0.331 | – | – |
| E2 | samo-gitbo-ab1-gp-s1 | adult#002 | 4 | 0.331 ± 0.060 | 0 | 400 | 0.939 ± 0.086 | 0.981 ± 0.026 | – | – |
| E2 | samo-gitbo-ab2-nofilter | adult#002 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.885 ± 0.211 | 0.831 ± 0.373 | – | – |
| E2 | samo-gitbo-ab2-nofilter-s1 | adult#002 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.996 ± 0.003 | 0.997 ± 0.003 | – | – |
| E2 | samo-gitbo-s1 | adult#002 | 5 | 0.253 ± 0.047 | 0 | 500 | 0.995 ± 0.005 | 0.997 ± 0.003 | – | – |
| E2 | samo-gitbo-v1-perobj | adult#002 | 5 | 0.001 ± 0.001 | 0 | 500 | – | – | 0.960 ± 0.034 | 0.962 ± 0.025 |
| E2 | samo-gitbo-v1-perobj-s1 | adult#002 | 5 | 0.234 ± 0.032 | 0 | 500 | – | – | 0.989 ± 0.017 | 0.995 ± 0.004 |
| E2 | gitbo-scalarized | adult#003 | 5 | – | – | 500 | 0.969 ± 0.015 | 0.976 ± 0.016 | – | – |
| E2 | gitbo-scalarized-s1 | adult#003 | 5 | – | – | 500 | 0.969 ± 0.058 | 0.998 ± 0.002 | – | – |
| E2 | samo-gitbo | adult#003 | 5 | 0.008 ± 0.010 | 0 | 500 | 0.964 ± 0.022 | 0.973 ± 0.028 | – | – |
| E2 | samo-gitbo-ab1-gp | adult#003 | 5 | 0.036 ± 0.029 | 0 | 500 | 0.891 ± 0.063 | 0.798 ± 0.142 | – | – |
| E2 | samo-gitbo-ab1-gp-s1 | adult#003 | 2 | 0.418 ± 0.001 | 0 | 200 | 0.963 ± 0.024 | 0.873 ± 0.132 | – | – |
| E2 | samo-gitbo-ab2-nofilter | adult#003 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.973 ± 0.015 | 0.971 ± 0.011 | – | – |
| E2 | samo-gitbo-ab2-nofilter-s1 | adult#003 | 5 | 0.000 ± 0.000 | 0 | 500 | 0.996 ± 0.002 | 0.998 ± 0.001 | – | – |
| E2 | samo-gitbo-s1 | adult#003 | 5 | 0.316 ± 0.026 | 0 | 500 | 0.988 ± 0.009 | 0.991 ± 0.009 | – | – |
| E2 | samo-gitbo-v1-perobj | adult#003 | 5 | 0.011 ± 0.012 | 0 | 500 | – | – | 0.967 ± 0.019 | 0.961 ± 0.026 |
| E2 | samo-gitbo-v1-perobj-s1 | adult#003 | 5 | 0.298 ± 0.071 | 0 | 500 | – | – | 0.986 ± 0.010 | 0.993 ± 0.005 |
| E2 | gitbo-scalarized | all | 15 | – | – | 1500 | 0.972 ± 0.022 | 0.980 ± 0.031 | – | – |
| E2 | gitbo-scalarized-s1 | all | 15 | – | – | 1500 | 0.986 ± 0.034 | 0.999 ± 0.002 | – | – |
| E2 | samo-gitbo | all | 15 | 0.023 ± 0.046 | 1 | 1500 | 0.945 ± 0.099 | 0.956 ± 0.089 | – | – |
| E2 | samo-gitbo-ab1-gp | all | 15 | 0.041 ± 0.057 | 0 | 1500 | 0.898 ± 0.121 | 0.841 ± 0.211 | – | – |
| E2 | samo-gitbo-ab1-gp-s1 | all | 9 | 0.406 ± 0.117 | 0 | 900 | 0.960 ± 0.058 | 0.957 ± 0.069 | – | – |
| E2 | samo-gitbo-ab2-nofilter | all | 15 | 0.000 ± 0.000 | 0 | 1500 | 0.944 ± 0.122 | 0.926 ± 0.211 | – | – |
| E2 | samo-gitbo-ab2-nofilter-s1 | all | 15 | 0.000 ± 0.000 | 0 | 1500 | 0.995 ± 0.003 | 0.995 ± 0.006 | – | – |
| E2 | samo-gitbo-s1 | all | 15 | 0.329 ± 0.098 | 0 | 1500 | 0.992 ± 0.007 | 0.993 ± 0.007 | – | – |
| E2 | samo-gitbo-v1-perobj | all | 15 | 0.015 ± 0.024 | 1 | 1500 | – | – | 0.967 ± 0.023 | 0.970 ± 0.024 |
| E2 | samo-gitbo-v1-perobj-s1 | all | 15 | 0.300 ± 0.105 | 0 | 1500 | – | – | 0.985 ± 0.015 | 0.995 ± 0.004 |
