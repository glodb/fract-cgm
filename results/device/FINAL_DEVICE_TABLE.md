# Final device table (paper 1): one build

Build: committed escalation firmware, git `3d8b2d0` (tree `firmware_escalation/`, tree hash `ebc0a469c44ea6f7d42e038301e079cc244fcfbd`); ESP-IDF v5.4; xtensa-esp-elf-gcc (crosstool-NG esp-14.2.0_20241119) 14.2.0; esp-tflite-micro 1.4.4; optimisation for performance; PSRAM off; Wi-Fi/BLE off; escalation step on (int8 level -50 = THR_S 0.0846). Settings and file hashes: `final_device/build_record.json`. Sending in the test was over USB serial, not Bluetooth; payload transfer time is not in any number below.

## Latency per window, with the escalation step included (microseconds; repeat 1 / 2 / 3; cycle counter, Step 5 method, 5 passes over 9,696 golden windows per repeat)

| CPU MHz | windows | median | p95 | max |
|---|---|---|---|---|
| 240 | 5 min | 88.7 / 88.7 / 88.7 | 92.1 / 92.1 / 92.1 | 190.2 / 190.2 / 190.2 |
| 240 | 15 min | 78.3 / 78.3 / 78.3 | 80.1 / 80.1 / 80.1 | 163.0 / 163.0 / 163.0 |
| 160 | 5 min | 131.6 / 131.6 / 131.6 | 136.8 / 136.8 / 136.8 | 229.5 / 229.5 / 229.5 |
| 160 | 15 min | 116.0 / 116.0 / 116.0 | 118.3 / 118.3 / 118.3 | 192.1 / 192.1 / 195.7 |
| 80 | 5 min | 261.5 / 261.5 / 261.5 | 272.4 / 272.4 / 272.4 | 340.9 / 340.9 / 340.9 |
| 80 | 15 min | 230.2 / 230.2 / 230.2 | 235.4 / 235.2 / 236.1 | 292.5 / 303.6 / 292.5 |

Parts at 240 MHz, 5 min windows (median, mean of 3 repeats): features + rules 45.77 us, forecaster 9.14 us, model Invoke 33.03 us, escalation step 0.76 us.

**Range caused by code placement:** the same model and features measured 87.6 to 103.0 us (median, 240 MHz) depending only on where the code sits in flash (padding test, `results/device/escalation_on_board/LATENCY_CAUSE.md`); the numbers above are for this one build.

## Memory of this build (bytes, `idf.py size`)

| item | stage 1 (deployment-like), 16,384 B arena | stage 1, 2,048 B arena | empty baseline | stage 1 cost (16 KB arena, minus baseline) | full test firmware (what was timed) |
|---|---|---|---|---|---|
| application image (.bin) | 252,224 | 252,224 | 196,800 | 55,424 | 375,104 |
| flash code (.text) | 128,264 | 128,264 | 91,364 | 36,900 | 162,728 |
| flash data (.rodata) | 58,668 | 58,668 | 40,336 | 18,332 | 142,676 |
| static RAM (.data + .bss) | 30,976 | 16,640 | 12,744 | 18,232 | 85,672 |

Tensor arena: reserved 16,384 B (or 2,048 B in the 2 KB build), used 1,164 B (`arena_used_bytes()` on the board). Stack (full test firmware, board reading, 3 repeats agree: True): main task 8,192 B configured, 4,968 B free = 3,224 B used; benchmark task 16,384 B configured, 12,556 B free = 3,828 B used. The stack of the stage-1-only variant was not read on the board.

Old Step 6 memory table (`results/device/memory.md`): built 2026-12-22 14:05 from the stage-1 variant of `firmware/` at commit 8415675 (after the Step 5 timing build 81b62cc, before the escalation step), 251,616 B image, no escalation code. The old Step 5 latency table came from the full test firmware at commit 81b62cc, a different code layout.

## Energy per window: estimate from datasheet currents, not measured (3.3 V, low - high, uJ; latencies above incl. escalation step; `final_device/energy_estimate_final.md`)

| CPU MHz | 5 min windows | 15 min windows |
|---|---|---|
| 240 | 15.0 - 25.7 | 13.2 - 22.7 |
| 160 | 17.3 - 30.1 | 15.3 - 26.5 |
| 80 | 24.5 - 42.8 | 21.6 - 37.7 |
