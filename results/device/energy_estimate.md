# Energy per window and per day: DATASHEET-BASED ESTIMATE (not a measurement)

> **Step 5/7 build, kept as history.** The device numbers for the paper come from one build (escalation firmware, git 3d8b2d0): see `results/device/FINAL_DEVICE_TABLE.md`. Built on the Step 5 latencies; the new estimate from datasheet currents, not measured, is `final_device/energy_estimate_final.md`.

**This is an estimate computed from the ESP32-S3 datasheet, not a measured energy.** No power meter was available, so no energy was measured. Direct measurement (INA219 on the supply for per-window energy, and a USB meter or INA219 for idle, busy and duty-cycled averages) is future work.

## Formula

energy per window = 3.3 V x I_active x t_window, with t_window = the median total latency of the window from Step 5 (`results/device/latency_summary.csv`, features + rules + forecaster + model `Invoke()`), at the same CPU frequency.
compute energy per day = windows per day x energy per window (288 windows at 5-min sampling, 96 at 15-min). The two extra day totals add what the chip draws between windows (see assumptions).

## Currents used (ESP32-S3 Series Datasheet v2.2, Table 5-9, page 67; 3.3 V, 25 C)

| CPU MHz | WAITI, dual core idle (Typ1 / Typ2 mA) | single core running 32-bit data access, other core idle (Typ1 / Typ2 mA) | single core running 128-bit data access, other core idle (Typ1 / Typ2 mA) |
|---|---|---|---|
| 240 | 32.9 / 47.6 | 51.2 / 65.9 | 72.4 / 87.9 |
| 160 | 27.6 / 42.3 | 39.9 / 54.6 | 54.4 / 69.2 |
| 80 | 22.0 / 36.1 | 28.4 / 42.6 | 35.1 / 49.6 |

Typ1 = all peripheral clocks disabled; Typ2 = all peripheral clocks enabled (datasheet footnotes). Light-sleep (Table 5-10, page 68): 240 uA typ.

## Results (3.3 V; chip only)

Low bound = Typ1 current of the 32-bit-data-access row; high bound = Typ2 current of the 128-bit-data-access row (ESP-NN kernels use the S3 vector instructions, so the model part may draw more than the 32-bit row).

| CPU MHz | sampling | windows/day | median window latency (us) | energy per window, low - high (uJ) | compute energy per day, low - high (mJ) |
|---|---|---|---|---|---|
| 240 | 5 min | 288 | 101.5 | 17.15 - 29.44 | 4.94 - 8.48 |
| 240 | 15 min | 96 | 91.0 | 15.38 - 26.41 | 1.48 - 2.54 |
| 160 | 5 min | 288 | 143.9 | 18.95 - 32.87 | 5.46 - 9.47 |
| 160 | 15 min | 96 | 128.3 | 16.89 - 29.30 | 1.62 - 2.81 |
| 80 | 5 min | 288 | 271.2 | 25.41 - 44.38 | 7.32 - 12.78 |
| 80 | 15 min | 96 | 239.8 | 22.48 - 39.26 | 2.16 - 3.77 |

Whole-day totals if the chip idles between windows (the firmware that was timed does not sleep) or sleeps (hypothetical, not implemented):

| CPU MHz | sampling | day total, CPU idling in WAITI between windows, low - high (J) | day total, light-sleep between windows, low - high (J) |
|---|---|---|---|
| 240 | 5 min | 9380 - 13572 | 68.4 - 68.4 |
| 240 | 15 min | 9380 - 13572 | 68.4 - 68.4 |
| 160 | 5 min | 7869 - 12061 | 68.4 - 68.4 |
| 160 | 15 min | 7869 - 12061 | 68.4 - 68.4 |
| 80 | 5 min | 6273 - 10293 | 68.4 - 68.4 |
| 80 | 15 min | 6273 - 10293 | 68.4 - 68.4 |

Reading the numbers: the energy of the detector's own computation is microjoules per window and millijoules per day; the whole-day total is dominated by what the chip draws while waiting, so the choice of idle state matters far more than the CPU frequency or the model.

## Assumptions and limits

- Datasheet v2.2 has no table of 'CPU-only active' current at 240, 160 and 80 MHz. Table 5-9 (Modem-sleep, Wi-Fi clock-gated, CPU running) is used as the closest published figure; the exact code mix of this firmware (float C features, int8 ESP-NN model from flash cache) is not one of the datasheet's test loads, hence the low-high range.
- Supply 3.3 V as in the datasheet; chip only. Board losses (regulator, USB-to-serial bridge, LEDs), the octal PSRAM (present on the N16R8 module but not initialised; the datasheet says the PSRAM adds current, e.g. 140 uA in light-sleep for 8 MB 8-line PSRAM) and the 16 MB flash are not included. The datasheet states that Table 5-9 values apply to chips without PSRAM, whose consumption 'might be higher'.
- Current is taken as constant during a window and equal to the table value; flash-cache misses, the 100 Hz FreeRTOS tick and the second core's idle state are not modelled (the benchmark task runs on core 1 and core 0 idles, which matches the 'other core in idle state' wording).
- Latency is the Step 5 median of the total per window at the same frequency; the maximum (interruptions) is ignored. Latencies were measured at 80, 160 and 240 MHz in separate builds.
- Light-sleep between windows is a hypothetical design: wake-up time and energy, RTC timer power and the BLE/radio are neglected, and the timed firmware does not implement it.
- Radio energy is not included (Wi-Fi and BLE were off); sending bytes costs additional energy that is not estimated here.
- Direct measurement is future work: INA219 or equivalent on the supply for per-window energy, plus idle, busy and duty-cycled averages as in the test plan Step 7.
