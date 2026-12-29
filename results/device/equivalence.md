# Board vs PC int8: equivalence on the golden set

Golden set: 5 series, 9696 rows (9657 with a reading). PC reference = TFLite int8 interpreter (`golden_pc.csv`). int8 decision threshold: output >= -19 (logit -0.8304).
Raw serial logs: `results/device/serial_raw_A_rx.log`, `serial_raw_B_rx.log` (the CSVs are rebuilt from them with `scripts/device_replay.py --check X --from-log`).

## Check A (model only): board runs the PC int8 input tensors

| comparison | rows | bit-exact int8 output | max |diff| (int8 steps) | mean |diff| (steps) | max |diff| in logit | decision flips |
|---|---|---|---|---|---|---|
| A: all rows | 9696 | 96.7100% | 1 | 0.03290 | 0.0504 | 0 |
| A: rows with a reading | 9657 | 96.6967% | 1 | 0.03303 | 0.0504 | 0 |

## Check B (end to end): board runs C features + forecaster + rules + model on the raw readings

- int8 input tensors identical to the PC input tensors: 9696 of 9696 rows (100.0000%); individual elements differing: 0 of 261792.
- dropout-timeout flags identical: 9696 of 9696.
- rule flags (range, rate, frozen, pisa) identical to the Python rules: 9696 of 9696.

| comparison | rows | bit-exact int8 output | max |diff| (int8 steps) | mean |diff| (steps) | max |diff| in logit | decision flips |
|---|---|---|---|---|---|---|
| B: all rows | 9696 | 96.7100% | 1 | 0.03290 | 0.0504 | 0 |
| B: rows with a reading | 9657 | 96.6967% | 1 | 0.03303 | 0.0504 | 0 |
| B: rows whose INPUT matched the PC (interpreter / kernel only) | 9696 | 96.7100% | 1 | 0.03290 | 0.0504 | 0 |
| B: rows whose input differed | 0 | - | - | - | - | - |

Rows with identical input but different output (would point to the interpreter/kernel): 319
- series 0 row 1: board -112, PC -113
- series 0 row 31: board -62, PC -61
- series 0 row 43: board -84, PC -85
- series 0 row 57: board -53, PC -52
- series 0 row 124: board -49, PC -48
- series 0 row 137: board -56, PC -55
- series 0 row 146: board -65, PC -66
- series 0 row 172: board -54, PC -55
- series 0 row 209: board -58, PC -57
- series 0 row 284: board -71, PC -70
- series 0 row 291: board -78, PC -79
- series 0 row 313: board -78, PC -77
- series 0 row 342: board 6, PC 7
- series 0 row 414: board -64, PC -63
- series 0 row 444: board -77, PC -76
- series 0 row 508: board -71, PC -72
- series 0 row 509: board -72, PC -71
- series 0 row 541: board -66, PC -65
- series 0 row 542: board -66, PC -67
- series 0 row 590: board -65, PC -64
- series 0 row 591: board -84, PC -85
- series 0 row 601: board -83, PC -82
- series 0 row 621: board -73, PC -72
- series 0 row 634: board -80, PC -79
- series 0 row 639: board -77, PC -76
- series 0 row 717: board -70, PC -69
- series 0 row 718: board -67, PC -66
- series 0 row 735: board -70, PC -69
- series 0 row 785: board -80, PC -79
- series 0 row 806: board -62, PC -61

Rows with a different input tensor: 0

Decision flips (board B vs PC int8, rows with a reading): 0

## Detection on the golden set (same evaluation code as the main results: `src/evaluate.py`, 60-minute detection window)

Golden set is small (5 series, one injection seed): read as a consistency check between the four score sources, not as a performance figure.

| scores from | alarms | event recall | false alarms per patient-day | events |
|---|---|---|---|---|
| PC float | 44 | 0.192 | 0.170 | 26 |
| PC int8 | 44 | 0.192 | 0.170 | 26 |
| board (B, end to end) | 44 | 0.192 | 0.170 | 26 |
| board (A, PC inputs) | 44 | 0.192 | 0.170 | 26 |

## Kernel diagnostic

The one-step output differences are a kernel-rounding difference, not a feature or ESP-NN effect: see `results/device/kernel_diagnostic.md` (board output is identical with ESP-NN on and off, 83 rows from the PC TFLite reference kernels and 319 from the XNNPACK delegate used for `golden_pc.csv`; no decision flips in any pair).
