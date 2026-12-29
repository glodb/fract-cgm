# Latency with the escalation step (240 MHz), beside the old values

Same board, same method as `results/device/latency.md` (cycle counter, 9,696 golden windows from flash, 20 warm-up windows, 5 full passes = 48,480 timings per build, no serial I/O in the timed region). All values in microseconds.
`escalation firmware` = this test (new folder `firmware_escalation/`); `control` = the same new source tree built with the escalation compiled out (`-D S1_ESC=0`), measured on the same day; `old (Step 5)` = `results/device/latency_summary.csv`, 240 MHz. Timer totals include the escalation step in the escalation build.

| sampling | part | old (Step 5) median / p95 / max | control median / p95 / max | **escalation firmware median / p95 / max** |
|---|---|---|---|---|
| 5 min | features + rules | 53.65 / 53.82 / 68.40 | 45.76 / 45.80 / 61.07 | 45.77 / 45.81 / 60.39 |
| 5 min | forecaster | 9.14 / 9.14 / 83.85 | 9.14 / 9.14 / 83.85 | 9.14 / 9.14 / 98.73 |
| 5 min | model Invoke | 38.70 / 38.70 / 140.78 | 33.00 / 33.00 / 111.04 | 33.03 / 33.04 / 137.19 |
| 5 min | total, old definition (tick + Invoke) | 101.48 / 102.32 / 204.95 | 87.90 / 87.94 / 166.03 | 87.94 / 88.31 / 188.12 |
| 5 min | escalation step, all windows | - | 0.00 / 0.00 / 0.01 | 0.76 / 0.76 / 27.94 |
| 5 min | escalation step, sent windows only | - | - | 4.45 / 4.45 / 9.17 |
| 5 min | **total with escalation** | - | 87.91 / 87.95 / 166.03 | 88.70 / 92.09 / 216.06 |
| 15 min | features + rules | 45.87 / 46.75 / 59.76 | 37.97 / 38.02 / 59.45 | 37.98 / 38.03 / 53.67 |
| 15 min | forecaster | 6.47 / 6.47 / 59.82 | 6.47 / 6.47 / 61.88 | 6.47 / 6.47 / 71.09 |
| 15 min | model Invoke | 38.70 / 38.70 / 75.88 | 33.00 / 33.00 / 68.56 | 33.03 / 33.35 / 95.17 |
| 15 min | total, old definition (tick + Invoke) | 91.05 / 92.79 / 144.22 | 77.47 / 78.98 / 133.66 | 77.50 / 79.26 / 148.45 |
| 15 min | escalation step, all windows | - | 0.00 / 0.00 / 0.01 | 0.76 / 2.05 / 6.09 |
| 15 min | escalation step, sent windows only | - | - | 2.05 / 2.05 / 4.09 |
| 15 min | **total with escalation** | - | 77.47 / 78.98 / 133.67 | 78.26 / 80.09 / 154.00 |
| all | features + rules | 53.50 / 53.82 / 68.40 | 45.49 / 45.80 / 61.07 | 45.50 / 45.80 / 60.39 |
| all | forecaster | 9.14 / 9.14 / 83.85 | 9.14 / 9.14 / 83.85 | 9.14 / 9.14 / 98.73 |
| all | model Invoke | 38.70 / 38.70 / 140.78 | 33.00 / 33.00 / 111.04 | 33.03 / 33.04 / 137.19 |
| all | total, old definition (tick + Invoke) | 101.35 / 101.66 / 204.95 | 87.63 / 87.94 / 166.03 | 87.66 / 87.97 / 188.12 |
| all | escalation step, all windows | - | 0.00 / 0.00 / 0.01 | 0.76 / 0.76 / 27.94 |
| all | escalation step, sent windows only | - | - | 4.45 / 4.45 / 9.17 |
| all | **total with escalation** | - | 87.63 / 87.95 / 166.03 | 88.45 / 90.68 / 216.06 |
