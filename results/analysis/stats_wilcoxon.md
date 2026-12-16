# Paired Wilcoxon signed-rank tests — E2

Pre-registered on 19 Oct 2026. E2 only; pairs are (patient, seed). Two-sided exact paired Wilcoxon signed-rank: full permutation distribution over all 2^n sign flips with mid-ranks for ties, zero differences dropped (`n` shows pairs and non-zero differences). Holm correction across all 14 tests. `median_diff` and the sides: first − second; `hv` = final hypervolume (feasible points, fixed per-patient reference point), `unsafe` = evaluations with c > 0.04 after the 20-point initial design. A comparison with fewer than 15 pairs is provisional.

Per-method means over all E2 runs (for cross-checking): gitbo-scalarized 2.87 unsafe, HV 0.0147 (n=15.0); gitbo-scalarized-s1 16.00 unsafe, HV 0.0331 (n=15.0); qnehvi 1.47 unsafe, HV 0.0394 (n=15.0); qparego 0.33 unsafe, HV 0.0399 (n=15.0); samo-gitbo 0.93 unsafe, HV 0.0151 (n=15.0); samo-gitbo-ab1-gp 0.40 unsafe, HV 0.0162 (n=15.0); samo-gitbo-ab1-gp-s1 3.11 unsafe, HV 0.0321 (n=9.0); samo-gitbo-ab2-nofilter 0.93 unsafe, HV 0.0152 (n=15.0); samo-gitbo-ab2-nofilter-s1 5.40 unsafe, HV 0.0323 (n=15.0); samo-gitbo-s1 4.47 unsafe, HV 0.0317 (n=15.0); samo-gitbo-v1-perobj 0.87 unsafe, HV 0.0153 (n=15.0); samo-gitbo-v1-perobj-s1 4.67 unsafe, HV 0.0329 (n=15.0); sobol 41.80 unsafe, HV 0.0160 (n=15.0).

## Results

| test | metric | n | median_diff | first | second | p | p_holm |
|---|---|---|---|---|---|---|---|
| a) samo-gitbo-s1 − gitbo-scalarized-s1 | hv | 15 (15 ≠ 0) | -0.0002 | 0.0317 ± 0.0134 | 0.0331 ± 0.0137 | 0.6387 | 1.0000 |
| a) samo-gitbo-s1 − gitbo-scalarized-s1 | unsafe | 15 (15 ≠ 0) | -11.0 | 4.5 ± 1.4 | 16.0 ± 5.1 | 0.0001 | 0.0009 |
| b) samo-gitbo-s1 − samo-gitbo-ab2-nofilter-s1 | hv | 15 (15 ≠ 0) | -0.0007 | 0.0317 ± 0.0134 | 0.0323 ± 0.0146 | 0.5995 | 1.0000 |
| b) samo-gitbo-s1 − samo-gitbo-ab2-nofilter-s1 | unsafe | 15 (11 ≠ 0) | -1.0 | 4.5 ± 1.4 | 5.4 ± 2.3 | 0.0869 | 0.5215 |
| c) samo-gitbo-s1 − samo-gitbo-v1-perobj-s1 | hv | 15 (15 ≠ 0) | 0.0000 | 0.0317 ± 0.0134 | 0.0329 ± 0.0152 | 1.0000 | 1.0000 |
| c) samo-gitbo-s1 − samo-gitbo-v1-perobj-s1 | unsafe | 15 (10 ≠ 0) | 0.0 | 4.5 ± 1.4 | 4.7 ± 2.4 | 0.6055 | 1.0000 |
| d) samo-gitbo-s1 − samo-gitbo | hv | 15 (15 ≠ 0) | 0.0112 | 0.0317 ± 0.0134 | 0.0151 ± 0.0058 | 0.0001 | 0.0009 |
| d) samo-gitbo-s1 − samo-gitbo | unsafe | 15 (15 ≠ 0) | 4.0 | 4.5 ± 1.4 | 0.9 ± 2.0 | 0.0002 | 0.0022 |
| e1) samo-gitbo-s1 − qnehvi | hv | 15 (15 ≠ 0) | -0.0056 | 0.0317 ± 0.0134 | 0.0394 ± 0.0162 | 0.0002 | 0.0018 |
| e1) samo-gitbo-s1 − qnehvi | unsafe | 15 (14 ≠ 0) | 3.0 | 4.5 ± 1.4 | 1.5 ± 2.5 | 0.0013 | 0.0107 |
| e2) samo-gitbo-s1 − qparego | hv | 15 (15 ≠ 0) | -0.0082 | 0.0317 ± 0.0134 | 0.0399 ± 0.0158 | 0.0001 | 0.0015 |
| e2) samo-gitbo-s1 − qparego | unsafe | 15 (14 ≠ 0) | 5.0 | 4.5 ± 1.4 | 0.3 ± 0.5 | 0.0001 | 0.0015 |
| f) samo-gitbo-ab1-gp-s1 − samo-gitbo-s1 (provisional) | hv | 9 (9 ≠ 0) | 0.0029 | 0.0321 ± 0.0129 | 0.0271 ± 0.0123 | 0.0039 | 0.0273 |
| f) samo-gitbo-ab1-gp-s1 − samo-gitbo-s1 (provisional) | unsafe | 9 (8 ≠ 0) | -2.0 | 3.1 ± 2.4 | 4.6 ± 1.5 | 0.2109 | 1.0000 |
