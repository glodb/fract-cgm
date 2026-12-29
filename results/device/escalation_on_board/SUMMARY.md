# Escalation step on the ESP32-S3 (paper 1, device test only)

Nothing was changed in any model, threshold, locked file or existing result (snapshot check of the paper 1 tree: changed 0, removed 0). The firmware was copied to `firmware_escalation/`; `features.c`, `model_data.h` and `stage1_params.h` are unchanged. The source changes are in `firmware_changes.diff`, and a source snapshot is in `firmware_src/`.

## What was added
If the board's own int8 score is at or above **-50** (the level for THR_S = 0.0846; generated at build time by `firmware_escalation/make_esc_params.py` from `results/final_thresholds.json` and `results/device/e20_export.json`, same formula as `scripts/device_bytes_per_day.py` line 13), the board assembles the escalated window and sends it. Otherwise it sends nothing for that window. Payload as in `scripts/device_bytes_per_day.py`: 8-byte header (window id u16, timestamp u32, int8 score, rule-flag byte) + the last 360 minutes of readings as uint16 (72 at 5 min, 24 at 15 min, 0xFFFF = missing): **152 B at 5 min, 56 B at 15 min**. Choices the byte definition left open (not tuned) are in `code/escalation_spec.py`: window id = tick counter, timestamp = the host's minutes since series start, readings rounded to whole mg/dL, a row without a reading sends nothing.

## What the board computes and what comes from the PC
- **The board computes itself:** all 27 stage 1 inputs from the raw readings (rules, window statistics, forecast residual with its float forecaster, scaling, int8 quantisation), the dropout-timeout flag, the int8 model output, the comparison with -50, the 6-hour reading buffer, the payload, and (test link only) a CRC-32 of the payload.
- **Compiled in, from paper 1 exports:** the model, scaler constants, forecaster weights and the level -50.
- **Comes from the PC (host script):** the raw readings and their times (minutes since series start) in time order, the sampling step of the series (command `S`), and the series/row tags on each line. The host sends no scores, features or windows.
- **Sending was over USB serial (115200 baud, text lines with the payload as hex and a CRC-32), not Bluetooth.** No BLE stack exists in this firmware. The payload bytes counted below are the decoded payload only; hex, line framing, tags and the CRC are not counted, and no radio time, link-layer framing or radio energy was measured.

## Expected from the PC, written before the run (`expected_from_pc.md`, 19:09, board not yet flashed)
437 windows (295 at 5 min, 142 at 15 min), **52,792 payload bytes**, from the PC int8 reference (`golden_pc.csv`) on the same 9,696 rows (9,657 with a reading).

## Replay of the 9,696 golden rows on the board (`comparison.json`, raw logs `serial_raw_*`)
| | PC expected | board |
|---|---|---|
| sent windows | 437 | **438** |
| payload bytes | 52,792 | **52,944** |
| 5 min / 15 min windows | 295 / 142 | 296 / 142 |

- **Missed windows (PC sends, board does not): 0. Extra windows (board sends, PC does not): 1**: series 2 row 2393, PC int8 -51, board int8 -50, i.e. one int8 step across the level; +152 B. This is the one decision flip at 0.0846 already listed in `results/device/equivalence_screener.md`.
- **Same window, different payload: 12 of 437.** Only the score byte differs, by exactly one int8 step (PC -48/board -49, 7/6, -49/-50, -38/-39, -45/-46, -38/-37, -49/-48, -48/-49, -48/-49, -23/-24, -25/-26, -40/-41; golden_id/row in `comparison.json`). The id, timestamp, rule flags and all 72 or 24 readings are identical on the other 425 windows and on these 12. These are the known one-step differences between the board's and the PC's int8 model output (`results/device/equivalence.md`), not a new effect.
- **Lost or damaged messages: none.** 9,696 of 9,696 `O` replies received, 438 of 438 `W` messages received, all with a valid CRC-32, none duplicated, no boot banner or timeout. For every series the board's own counters (scored, sent, bytes) equal what the host received. Every row the board scored at -50 or above has exactly one message, and there is no message without such a row.
- **Repeatability:** a second full replay gave byte-identical `O` rows and `W` messages (`*_run2*`).
- The 296 and 142 windows are what `results/device/bytes_per_day.md` predicted from the board's int8 outputs on this golden set (296 of 7,749 and 142 of 1,908). 296 x 152 + 142 x 56 = 52,944 B.
- Nothing was tuned. The disagreement with the PC (one extra window, twelve one-step score bytes) is reported as found.

## Latency with the step included, 240 MHz (`latency_with_escalation.md`, raw `latency_raw_240MHz_*.csv`)
Same method as Step 5 (cycle counter, 9,696 windows from flash, 20 warm-ups, 5 passes, no serial I/O in the timed region). Microseconds, median [p95] (max):
| | old (Step 5) | control (same new tree, step compiled out) | with escalation |
|---|---|---|---|
| total, tick + Invoke, 5 min | 101.48 [102.32] (204.95) | 87.90 [87.94] (166.03) | 87.94 [88.31] (188.12) |
| total, tick + Invoke, 15 min | 91.05 [92.79] (144.22) | 77.47 [78.98] (133.66) | 77.50 [79.26] (148.45) |
| escalation step, all windows | - | 0.00 | 0.76 [0.76] (27.94) |
| escalation step, window sent, 5 min / 15 min | - | - | 4.45 / 2.05 (max 9.17) |
| **total including the escalation step, 5 min / 15 min** | - | 87.91 / 77.47 | **88.70 / 78.26** |

The escalation step adds about 0.8 us (under 1%) to a window and about 4.5 us (5 min) or 2.1 us (15 min) when a window is sent. This is the time to update the buffer, compare and assemble the payload; **the USB transfer (and a Bluetooth transfer) is not included.** **The control build, which has no escalation code, is about 14% faster than the old Step 5 values (87.6 vs 101.4 us median, all windows).** Cause found later: code placement in flash (see `LATENCY_CAUSE.md`); compare the escalation build with the control, not with the old column. Final numbers: `results/device/FINAL_DEVICE_TABLE.md`.

## Memory with the step included (`memory_with_escalation.md/.csv`, raw `memory_raw/`)
Flash and static RAM from `idf.py size`, bytes:
| build | image | flash code | flash data | static RAM (.data + .bss) |
|---|---|---|---|---|
| stage 1, 16 KB arena, old Step 6 | 251,616 | 127,704 | 58,620 | 30,656 |
| stage 1, 16 KB arena, control (step compiled out) | 251,808 | 127,840 | 58,668 | 30,656 |
| **stage 1, 16 KB arena, with escalation** | **252,224** | 128,264 | 58,668 | **30,976** |
| stage 1, 2 KB arena, control | 251,808 | 127,840 | 58,668 | 16,320 |
| **stage 1, 2 KB arena, with escalation** | **252,224** | 128,264 | 58,668 | **16,640** |

The step costs **+416 B image (+424 B flash code) and +320 B static RAM** over the control: the reading buffer (72 x 2 B plus counters) and one 152-byte payload buffer. The control is 192 B larger than the old Step 6 image (cause not investigated; the new source tree path and an unused output pointer are possible). Runtime figures come from the full test firmware (`runtime_heap_stack_esc.txt`): arena used 1,164 B (unchanged), main task stack 4,968 B free (old 4,984), benchmark task stack 12,556 B free with escalation (12,572 B in the control, 12,748 B old). The step allocates nothing on the heap. Free internal heap is 13,888 B lower than in the old reading (301,788 vs 315,676 after a golden run; minimum 284,964 vs 298,852); this is because the test firmware now holds two extra per-window benchmark arrays and the test-link buffers (about 13 KB of static test data), not the detector.

## Limits
One board, one build per variant, the 5 golden series only (seed-1 test persons), 9,696 rows; PC reference = TFLite int8 interpreter. No Bluetooth, no radio energy, no link-layer overhead, no USB transfer time. Timestamp, window id and rounding are the choices listed above. Only the sending side was built; there is no receiver, XGBoost filter or persistence rule on a phone in this test. Seven build folders in `firmware_escalation/` (about 1.9 GB) can be deleted; the binaries are rebuilt by `firmware_src/build.sh`.
