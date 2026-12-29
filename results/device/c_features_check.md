# C features vs Python features on the golden set

Rows 9696 in 5 series. Float32 C (gcc, -O2, no FMA contraction) against float64 pandas.

| feature | max abs err | max rel err | rows with NaN mismatch |
|---|---|---|---|
| r_range | 0 | 0 | 0 |
| r_rate | 0 | 0 | 0 |
| r_frozen | 0 | 0 | 0 |
| r_pisa | 0 | 0 | 0 |
| rate_abs | 4.77e-07 | 6.8e-06 | 0 |
| frozen_run_min | 0 | 0 | 0 |
| since_valid_min | 0 | 0 | 0 |
| g | 0 | 0 | 0 |
| dev120 | 3.05e-05 | 15.3 | 0 |
| maxjump60 | 2.48e-05 | 6.76e-06 | 0 |
| miss60 | 0 | 0 | 0 |
| valid60 | 0 | 0 | 0 |
| step_norm | 0 | 0 | 0 |
| mean30 | 3.05e-05 | 1.19e-07 | 0 |
| std30 | 1.72e-05 | 1 | 0 |
| min30 | 0 | 0 | 0 |
| max30 | 0 | 0 | 0 |
| slope30 | 1.67e-06 | 6.77e-06 | 0 |
| mean120 | 3.05e-05 | 1.83e-07 | 0 |
| std120 | 1.63e-05 | 16.3 | 0 |
| min120 | 0 | 0 | 0 |
| max120 | 0 | 0 | 0 |
| slope120 | 2.38e-07 | 6.74e-06 | 0 |
| fc_res | 5.54e-06 | 0.0435 | 0 |
| fc_absmax60 | 5.54e-06 | 9.08e-05 | 0 |
| fc_mean60 | 2.15e-06 | 0.00463 | 0 |
| fc_ok | 0 | 0 | 0 |

int8 input tensors identical: 9696 of 9696 rows (100.000%); timeout flags identical: 9696 of 9696.

Rows whose int8 input differs: 0 (listed with the features that differ; steps = C minus Python)
