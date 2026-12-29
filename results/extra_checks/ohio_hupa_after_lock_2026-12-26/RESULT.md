# Extra check made AFTER the lock (2026-12-26): main 5-min result without OhioT1DM and HUPA-UCM test persons

Not part of the locked result. Same saved per-person alarm counts (`results/final_test_counts.csv.gz`), same thresholds, same bootstrap (2000 draws, seed 0); nothing retrained or tuned. The 78-person columns reproduce `results/final_table.csv` exactly (60 rows compared, 0 differ; `reproduction_check.txt`).
Persons removed: the 2 OhioT1DM test persons and the 3 HUPA-UCM test persons (identifiers withheld in this copy). Cell = recall within 60 min [95% interval] / false alarms per patient-day. Timeout off; the timeout-on table is in `recompute_5min.csv`.

## Target 0.1

| method | 78 (locked) ev=5957 | 76 (no Ohio) ev=5772 | 73 (no Ohio, no HUPA) ev=5517 |
|---|---|---|---|
| cascade | 0.306 [0.291, 0.321] / 0.19 | 0.304 [0.290, 0.320] / 0.19 | 0.298 [0.285, 0.312] / 0.08 |
| autoencoder_large | 0.010 [0.005, 0.015] / 0.10 | 0.010 [0.005, 0.016] / 0.10 | 0.009 [0.005, 0.013] / 0.09 |
| autoencoder_small | 0.010 [0.007, 0.014] / 0.08 | 0.010 [0.007, 0.014] / 0.08 | 0.010 [0.007, 0.014] / 0.08 |
| cusum | 0.090 [0.081, 0.100] / 0.09 | 0.089 [0.080, 0.099] / 0.09 | 0.086 [0.077, 0.094] / 0.05 |
| iforest | 0.004 [0.002, 0.006] / 0.04 | 0.004 [0.002, 0.006] / 0.04 | 0.004 [0.002, 0.006] / 0.04 |
| kalman_chi2 | 0.129 [0.116, 0.144] / 0.23 | 0.128 [0.115, 0.143] / 0.23 | 0.121 [0.112, 0.130] / 0.07 |
| stage1_alone | 0.234 [0.221, 0.247] / 0.18 | 0.234 [0.220, 0.247] / 0.18 | 0.227 [0.216, 0.239] / 0.09 |

## Target 0.2

| method | 78 (locked) ev=5957 | 76 (no Ohio) ev=5772 | 73 (no Ohio, no HUPA) ev=5517 |
|---|---|---|---|
| cascade | 0.353 [0.335, 0.371] / 0.32 | 0.351 [0.333, 0.369] / 0.31 | 0.343 [0.327, 0.359] / 0.17 |
| autoencoder_large | 0.025 [0.018, 0.035] / 0.22 | 0.026 [0.018, 0.035] / 0.22 | 0.024 [0.017, 0.033] / 0.20 |
| autoencoder_small | 0.021 [0.016, 0.027] / 0.18 | 0.022 [0.016, 0.028] / 0.18 | 0.022 [0.016, 0.028] / 0.18 |
| cusum | 0.090 [0.081, 0.100] / 0.09 | 0.089 [0.080, 0.099] / 0.09 | 0.086 [0.077, 0.094] / 0.05 |
| iforest | 0.014 [0.008, 0.019] / 0.13 | 0.014 [0.008, 0.020] / 0.13 | 0.013 [0.008, 0.019] / 0.12 |
| kalman_chi2 | 0.157 [0.144, 0.173] / 0.33 | 0.156 [0.143, 0.171] / 0.32 | 0.151 [0.140, 0.160] / 0.14 |
| stage1_alone | 0.298 [0.284, 0.313] / 0.33 | 0.297 [0.282, 0.312] / 0.32 | 0.290 [0.279, 0.302] / 0.18 |

## Target 0.5

| method | 78 (locked) ev=5957 | 76 (no Ohio) ev=5772 | 73 (no Ohio, no HUPA) ev=5517 |
|---|---|---|---|
| cascade | 0.402 [0.384, 0.420] / 0.53 | 0.399 [0.381, 0.417] / 0.51 | 0.391 [0.375, 0.407] / 0.34 |
| autoencoder_large | 0.058 [0.045, 0.073] / 0.54 | 0.058 [0.045, 0.074] / 0.55 | 0.057 [0.044, 0.073] / 0.51 |
| autoencoder_small | 0.059 [0.048, 0.071] / 0.47 | 0.059 [0.048, 0.072] / 0.47 | 0.059 [0.048, 0.072] / 0.47 |
| cusum | 0.165 [0.150, 0.179] / 0.46 | 0.163 [0.148, 0.177] / 0.46 | 0.159 [0.146, 0.172] / 0.37 |
| iforest | 0.035 [0.025, 0.046] / 0.34 | 0.035 [0.025, 0.047] / 0.34 | 0.033 [0.023, 0.045] / 0.33 |
| kalman_chi2 | 0.210 [0.194, 0.229] / 0.56 | 0.208 [0.191, 0.226] / 0.56 | 0.203 [0.189, 0.216] / 0.35 |
| stage1_alone | 0.354 [0.338, 0.370] / 0.57 | 0.352 [0.336, 0.368] / 0.56 | 0.343 [0.331, 0.356] / 0.39 |

## Single-point methods

| method | 78 (locked) ev=5957 | 76 (no Ohio) ev=5772 | 73 (no Ohio, no HUPA) ev=5517 |
|---|---|---|---|
| rules_only | 0.504 [0.487, 0.521] / 3.86 | 0.503 [0.484, 0.521] / 3.85 | 0.498 [0.482, 0.516] / 3.75 |
| screener_only | 0.554 [0.537, 0.572] / 2.76 | 0.550 [0.534, 0.566] / 2.74 | 0.544 [0.527, 0.559] / 2.54 |

