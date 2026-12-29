# Recall on 10 types, without frozen and hypo_masking_naive (read only, 5 min, target 0.2, timeout off, 78 test persons)

Source: `results/final_test_counts.csv.gz` (saved alarms of the single test pass), matching as in `final_table.csv` (detected within 60 min). Bootstrap: persons resampled, 2,000 draws, seed 0, same weights for all methods (as `scripts/final_summary.py`). Nothing retrained or rescored.

**Check against the final table (all 12 types):** FRACT 0.353, Stage 1 alone 0.298, Kalman 0.157; identical to `final_table.csv` recall60 (to 1e-12): True; identical 95% intervals: True.

## Events caught (detected within 60 min)

| Method | all 12 types | of which frozen | of which hypo_masking_naive | frozen + naive together | other 10 types |
|---|---|---|---|---|---|
| FRACT | 2,100 of 5,957 | 555 of 582 | 271 of 284 | 826 of 866 | 1,274 of 5,091 |
| Stage 1 alone | 1,778 of 5,957 | 569 of 582 | 277 of 284 | 846 of 866 | 932 of 5,091 |
| Kalman + chi-square | 937 of 5,957 | 37 of 582 | 19 of 284 | 56 of 866 | 881 of 5,091 |

## Recall (95% person-level bootstrap interval)

| Method | all 12 types | 10 types without frozen and hypo_masking_naive | frozen + hypo_masking_naive |
|---|---|---|---|
| FRACT | 0.353 [0.335, 0.371] | 0.250 [0.232, 0.270] | 0.954 [0.935, 0.970] |
| Stage 1 alone | 0.298 [0.284, 0.313] | 0.183 [0.170, 0.198] | 0.977 [0.963, 0.988] |
| Kalman + chi-square | 0.157 [0.144, 0.173] | 0.173 [0.159, 0.189] | 0.065 [0.045, 0.086] |

## Paired differences (same bootstrap draws)

| Difference | all 12 types | 10 types |
|---|---|---|
| FRACT minus Kalman + chi-square | +0.195 [+0.178, +0.214] | +0.077 [+0.062, +0.094] |
| FRACT minus Stage 1 alone | +0.054 [+0.042, +0.067] | +0.067 [+0.054, +0.081] |

The 10 types are: bias, delay, drift, dropout, hypo_masking, noise_spike, pisa, ramp, replay, stealthy_meal.
`counts_by_type.csv` has caught/events for every type and method; `recall_summary.csv` the numbers above.
