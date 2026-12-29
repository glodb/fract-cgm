# Why the control build is ~14% faster than the old Step 5 numbers

Measurement and comparison only. No model, threshold, locked file or existing result was changed (`p2_snapshot.py verify`: changed 0, removed 0). Raw data, scripts and logs: `latency_cause/` (`latency_repeats.md`, `repeats_summary.csv`, `padding_experiment.csv`, `build_comparison.md`, `raw_*.csv`, `logs/`).

## Answer in short

- **Cause (likely, measured by experiment): code placement in flash.** The two builds contain the same `features.c`, the same model and the same sdkconfig, built by the same compiler with the same flags. The later `main.cc` edits (stack-high-water output, heap printf, `H` command, `S1_ARENA`) made the code in front of the hot code a few hundred bytes longer. This moved the hot code (`s1_tick`, the TFLM `Invoke`, ESP-NN) by +316 bytes in flash. Moving the code by a few bytes changes how many cycles the same instructions take on the ESP32-S3.
- **Proof by experiment:** I rebuilt the Step 5 source and added only N bytes of unused padding in front of the hot code. Median total latency: 101.8 us (N = 0), 102.2 (4), 102.6 (8), 103.0 (12), then **87.6 us for every N from 16 to 32**. That is the same 87.6 us as the final firmware and the control. The final source's +316 B shift is 28 mod 32, which is the same class as these padded builds, so it lands in the fast state.
- **Not the cause:** board, USB, toolchain, flags, sdkconfig, measurement method, model, `features.c`, temperature or run-to-run noise.
- **What is NOT proven:** which hardware mechanism makes the 14% (instruction fetch alignment, flash cache line mapping, or something else). I did not trace it. The experiment shows only that it depends on the position of the code in flash and not on the code itself.

## 1. Original firmware rebuilt unchanged, three repeats (Step 5 method, 240 MHz, 5 passes of 9,696 windows each)

Each repeat was flashed again before measuring. Median [p95] (max), total = features + rules + forecaster + `Invoke`.

| build | repeat 1 / 2 / 3 median total, all windows (us) | 5 min | 15 min | features + rules | forecaster | `Invoke` |
|---|---|---|---|---|---|---|
| Step 5 source (git 81b62cc), rebuilt now | 101.35 / 101.35 / 101.35 | 101.48 | 91.05 | 53.50 | 9.14 | 38.70 |
| old Step 5 numbers (`results/device/latency_summary.csv`) | 101.35 | 101.5 | 91.0 | | | |
| final source `firmware/` (as committed), rebuilt now | 87.62 / 87.62 / 87.62 | 87.90 | 77.46 | 45.48 | 9.14 | 33.01 |
| control build in `firmware_escalation` (escalation compiled out) | 87.63 / 87.63 / 87.63 | 87.90 | 77.47 | 45.49 | 9.14 | 33.00 |

- The rebuilt Step 5 source gives the old Step 5 value exactly (101.35 us; 15,034 / 9,288 cycles for tick / `Invoke`). The old Step 5 measurement is therefore reproducible, and it is not an error.
- The rebuilt final source and the control are 87.6 us. The difference to Step 5 is 13.7 us (13.5%): features + rules −1,922 cycles, `Invoke` −1,368 cycles, forecaster 0.
- Medians are identical across the three repeats (to 0.01 us). Single windows can differ between passes by a few hundred cycles (cache state), but this does not change the medians or p95.

## 2. Compiler, flags, memory placement

- Same compiler for all builds: xtensa-esp-elf-gcc esp-14.2.0_20241119 (14.2.0), ESP-IDF v5.4. Compile flags for `features.c`, `main.cc` and the ESP-NN assembly file are identical in all builds. The control and escalation builds add only `-DS1_ESC=0/1`.
- The rebuild is exact: the rebuilt final firmware differs from the original `firmware/build/fract_stage1.bin` in 77 bytes (build time, date and the two hashes); the rebuilt Step 5 source at 160 MHz differs from the original `build_f160` image only in build time/date, version string and hashes. The same code and data bytes, so no toolchain drift.
- `sdkconfig` of Step 5 (`sdkconfig_used.txt`) equals the rebuilt Step 5 sdkconfig.
- Placement, Step 5 vs final (`latency_cause/build_comparison.md`): flash text of the hot code is shifted by +316 B (`s1_forecast`, `s1_tick`, TFLM, ESP-NN all by the same +316 B); the model flatbuffer moved by +0x130 B (0x3c03b900 to 0x3c03ba30); IRAM text is 60 B larger; DRAM data and the tensor arena are unchanged in size. The control tree puts the arena at a different address than the final firmware (0x3fca2fe0 vs 0x3fc9fc70) but has the same latency, so the arena/DRAM address is not the driver.
- Cache geometry (ESP32-S3 here): instruction cache 16 KB, 8-way, 32-B lines; data cache 32 KB, 8-way. `s1_tick` is at 0x4200b2d4 (Step 5) and 0x4200b410 (final).

## 3. Controlled experiment (only the placement is changed)

Step 5 source plus N unused bytes inside `app_main` (never executed), so all code after it moves by N. One pass each (cycles are the same in every pass for the median), 240 MHz:

| N bytes | `s1_tick` address | tick cycles | `Invoke` cycles | total (us) |
|---|---|---|---|---|
| 0 | 0x4200b2e0 | 15,312 | 9,117 | 101.78 |
| 4 | 0x4200b2e4 | 15,359 | 9,171 | 102.21 |
| 8 | 0x4200b2e8 | 15,408 | 9,219 | 102.61 |
| 12 | 0x4200b2ec | 15,462 | 9,264 | 103.03 |
| 16 | 0x4200b2f0 | 13,107 | 7,923 | 87.65 |
| 20 / 24 / 28 / 32 | 0x4200b2f4 ... 0x4200b300 | 13,107 | 7,923 | 87.65 |

All 498 symbols after the padding moved by exactly N (checked with `nm`), so nothing else changed. The fast state (13,107 / 7,923 cycles) is bit-for-bit the cycle count of the rebuilt final firmware (13,107 / 7,923). The forecaster cycles stay 2,193 in every case. N = 0 here is not exactly the old Step 5 build (the padding branch itself moves the code by 12 B), which is why it reads 101.78 and not 101.35.
Limit: only 9 positions in a 4-byte grid were tested, so the exact boundary and how often a slow state appears at other shifts are not known.

## 4. Which numbers the paper should report

1. Report the latency of **the firmware image whose memory is reported**, with its own layout: the final firmware (`firmware/`, rebuilt now): **87.6 us median (5 min 87.9; 15 min 77.5), p95 87.9, max 164.4 us** at 240 MHz (all windows). The old 101.35 us belongs to an earlier layout of the same model and features and must not be mixed with it. Check that the memory table (Step 6) and the energy estimate use the same build; the old Step 5 value (101.5 us at 5 min) is what `results/device/energy_estimate.md` uses. That file is an existing result and I did not change it; it should be recomputed from the final-firmware latency or the text should say it used the Step 5 build.
2. State in one sentence that code placement alone changes the latency by up to ~14% (87.6 to 101.4 us, same code and model, shown by a padding test), and give both numbers as a range; this is a real property of this device (flash-executed code), so a reader who rebuilds may see either value.
3. Escalation step cost: use the escalation build against its own control (same layout): +0.76 us median over all windows, +4.45 us (5 min) / +2.05 us (15 min) when a window is sent. Do not subtract the old Step 5 value from the escalation build.
4. Do not report the 160 MHz and 80 MHz figures as comparable to the new 240 MHz figure; they are Step 5 measurements from the older layout (the 160 MHz rebuild is byte-identical to the original, so those values remain valid for that layout). If the paper uses the new layout, 160 / 80 MHz need a new run.

## Housekeeping

- The board currently runs the escalation firmware (`firmware_escalation/build_full_esc`), flashed at the end.
- `firmware_rebuilds/` (about 1.3 GB, build trees) and `firmware_escalation/` are untracked and not committed.
