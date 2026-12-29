# Device results summary (stage 1 on the ESP32-S3)

Every cell names the file it comes from. All ESP32-S3 numbers are from ONE build (escalation firmware, git 3d8b2d0, escalation step included; see FINAL_DEVICE_TABLE.md); the older Step 5 and Step 6 files in this folder are kept as history. Energy is an ESTIMATE FROM DATASHEET CURRENTS, not measured. Bytes per day are COMPUTED from payload definitions; no BLE link was built.

## Table E8, stage 1 row (score cutoff; the evidential and ensemble variants were dropped because single-pass uncertainty added nothing, so no rows are reported for them)

| quantity | value | source |
|---|---|---|
| latency per window, 240 MHz, 5-min windows (median / p95) | 88.7 / 92.1 us | final_device/latency_summary_final.csv |
| latency per window, 240 MHz, 15-min windows (median / p95) | 78.3 / 80.1 us | final_device/latency_summary_final.csv |
| latency per window, 80 MHz, 5-min windows (median / p95) | 261.5 / 272.4 us | final_device/latency_summary_final.csv |
| latency per window, 80 MHz, 15-min windows (median / p95) | 230.2 / 236.1 us | final_device/latency_summary_final.csv |
| of which at 240 MHz, 5 min: features + rules / forecaster / model Invoke (median) | 45.8 / 9.1 / 33.0 us | final_device/latency_summary_final.csv |
| int8 model size | 4880 bytes (SHA-256 71c2e5a68f1cbe9f...) | e20_export.json |
| flash cost of stage 1 (image, against an empty baseline) | 55,424 B (flash code +36,900, flash data +18,332) | final_device/memory_final.csv, final_device/memory_raw/size_*.txt |
| static RAM cost of stage 1: as shipped (16 KB arena) / 2 KB arena | 18,232 / 3,896 B | final_device/memory_final.csv |
| tensor arena used | 1,164 B | final_device/raw/heap_stack_240MHz_rep*.txt |
| stack used (test firmware tasks) | 3,224 B (main), 3,828 B (benchmark) | final_device/raw/heap_stack_240MHz_rep*.txt |
| ESTIMATED energy per window, 240 MHz, 5 min (low - high) | 15.0 - 25.7 uJ | final_device/energy_estimate_final.csv (datasheet v2.2 Table 5-9 x final-build latency) |
| ESTIMATED energy per window, 80 MHz, 5 min (low - high) | 24.5 - 42.8 uJ | final_device/energy_estimate_final.csv |
| ESTIMATED compute energy per day, 240 MHz: 288 windows (5 min) / 96 windows (15 min) | 4.3 - 7.4 mJ / 1.3 - 2.2 mJ | final_device/energy_estimate_final.csv |
| ESTIMATED whole-day energy, 240 MHz, CPU idling between windows / light-sleep between windows (hypothetical) | 9380 - 13572 J / about 68 J | final_device/energy_estimate_final.csv |
| COMPUTED bytes per day, 5-min sampling: every reading / escalated windows only (share 0.069) | 1728 / 3031 B | bytes_per_day.csv |
| COMPUTED bytes per day, 15-min sampling: every reading / escalated windows only (share 0.126) | 576 / 678 B | bytes_per_day.csv |

## Board versus PC int8 (golden set: 5 series, 9696 windows)

- int8 input tensors from the C features identical to the PC input tensors: all rows (equivalence.md; c_features_check.md for the PC build of the same C code).
- int8 outputs bit-exact (check B, end to end): 96.71% of windows; maximum difference 1 int8 step; decision flips at the locked threshold: 0 (check B), 0 (check A, PC inputs) (golden_pc.csv, golden_board_A.csv, golden_board_B.csv).
- The one-step differences come from kernel rounding, not from the features or ESP-NN: identical with ESP-NN on and off; 83 windows differ from the TFLite PC reference kernels and 319 from the XNNPACK delegate (kernel_diagnostic.md).

## Settings

- Board: YD-ESP32-S3 (silkscreen YD-ESP32-23 2022-V1.3), module ESP32-S3-N16R8 (16 MB flash, 8 MB octal PSRAM, PSRAM not initialised), chip revision v0.2 (boot_log.txt).
- CPU frequency: 240 MHz (main), 160 and 80 MHz (separate builds); power management off; Wi-Fi and Bluetooth off (sdkconfig_used.txt).
- ESP-IDF v5.4; esp-tflite-micro 1.4.4; esp-nn 1.6.0 (dependencies.lock); ESP-NN kernels ON (CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y, CONFIG_NN_OPTIMIZED=y); compiler xtensa-esp-elf-gcc 14.2.0 (crosstool-NG esp-14.2.0_20241119), optimisation for performance (CONFIG_COMPILER_OPTIMIZATION_PERF=y).
- Tensor arena: static, internal RAM (16,384 B as shipped); PSRAM off, nothing in PSRAM (memory.md).
- Model: clock-free stage 1, 27 inputs, 27-32-16-1, 1,441 parameters, int8 (input scale 0.0470588, zero point -1); forecaster float32 C code (353 weights at 5 min, 225 at 15 min); export with TensorFlow 2.22.0.
- Meter: none. Energy is a datasheet estimate (ESP32-S3 Series Datasheet v2.2, Table 5-9, p.67, 3.3 V).

## Not done / limits

- No measured energy (future work: INA219 or similar for per-window energy; idle, busy and duty-cycled averages).
- No BLE link, phone app or cloud path; bytes per day are application-payload bytes from the stated payload layouts. With the 6-hour raw window per escalated window the escalated-only payload is larger than sending every reading (bytes_per_day.md); shorter payloads were not evaluated.
- Readings are replayed from datasets, not from a live sensor; one board; golden set of 5 series with one injection seed (equivalence is a consistency check, not a performance figure).
- Latency was measured with the 16 KB arena; the 2 KB arena build was size-checked only. Latency depends on code placement in flash (87.6 to 103.0 us at 240 MHz for the same code; escalation_on_board/LATENCY_CAUSE.md).
- Phone stage: the locked XGBoost filter and persistence rule ran as a command-line program on one Android phone over USB (results/phone/PHONE_SUMMARY.md), not as an app and not over Bluetooth; stage 2 classifiers (CNN, GRU) were not run on a device.
