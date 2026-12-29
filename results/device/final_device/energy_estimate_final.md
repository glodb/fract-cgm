# Energy per window and per day with the final-build latencies: ESTIMATE FROM DATASHEET CURRENTS, NOT MEASURED

**This is an estimate from datasheet currents, not measured.** No power meter was available; no energy was measured. It replaces nothing: the old file `results/device/energy_estimate.md` (Step 5 latencies, older code placement) is unchanged.

Formula and currents are the same as in `results/device/energy_estimate.md` (`scripts/device_energy_estimate.py`): energy per window = 3.3 V x I_active x t_window; I_active low = Typ1 current of the 32-bit-data-access row, high = Typ2 current of the 128-bit-data-access row (ESP32-S3 datasheet v2.2, Table 5-9, p.67); idle states from Table 5-9 (WAITI) and Table 5-10 (light-sleep 240 uA). Chip only, 3.3 V, board losses and radio not included.
t_window = **mean over the three repeats of the median total latency of this build, including the escalation step** (`latency_final_summary.csv`, tick + model Invoke + escalation step). 288 windows per day at 5 min, 96 at 15 min.

| CPU MHz | sampling | windows/day | latency used (us) | energy per window, low - high (uJ) | compute energy per day, low - high (mJ) |
|---|---|---|---|---|---|
| 240 | 5 min | 288 | 88.7 | 14.99 - 25.73 | 4.32 - 7.41 |
| 240 | 15 min | 96 | 78.3 | 13.22 - 22.70 | 1.27 - 2.18 |
| 160 | 5 min | 288 | 131.6 | 17.33 - 30.06 | 4.99 - 8.66 |
| 160 | 15 min | 96 | 116.0 | 15.28 - 26.50 | 1.47 - 2.54 |
| 80 | 5 min | 288 | 261.5 | 24.51 - 42.80 | 7.06 - 12.33 |
| 80 | 15 min | 96 | 230.2 | 21.58 - 37.68 | 2.07 - 3.62 |

Whole-day totals (CPU idling in WAITI between windows, as the timed firmware does / light-sleep between windows, hypothetical, not implemented):

| CPU MHz | sampling | day total, WAITI idle, low - high (J) | day total, light-sleep, low - high (J) |
|---|---|---|---|
| 240 | 5 min | 9380 - 13572 | 68.4 - 68.4 |
| 240 | 15 min | 9380 - 13572 | 68.4 - 68.4 |
| 160 | 5 min | 7869 - 12061 | 68.4 - 68.4 |
| 160 | 15 min | 7869 - 12061 | 68.4 - 68.4 |
| 80 | 5 min | 6273 - 10293 | 68.4 - 68.4 |
| 80 | 15 min | 6273 - 10293 | 68.4 - 68.4 |

Same limits as the old file: no CPU-only 'active' table exists in the datasheet for these frequencies (Table 5-9, Wi-Fi clock-gated modem-sleep, is the closest); the code mix of this firmware is not that of the datasheet test; PSRAM present on the module but not used; the escalation payload transfer (USB in the test, Bluetooth in a product) is NOT included. Direct measurement (INA219 on the supply) is future work.
