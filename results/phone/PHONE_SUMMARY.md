# Phone stage test: locked filter and persistence rule on a Redmi Note 14 Pro over USB (paper 1)

No model, threshold or existing result was changed; nothing was tuned. No app, no Bluetooth: a static arm64 command-line program run with `adb shell` from `/data/local/tmp/fract_phone/`, no root. Files: `phone_cli/` (source, message definition, build and run scripts), `scripts/phone_*.py`, `results/phone/`.

## Checks before the run
1. **Filter = V2.** Retrained with the exact `scripts/final_table.py` settings on the FILT persons only (train-role group 1, injection seeds 110/111, 500 trees, depth 4, seed 0; no test person loaded): same screener threshold (0.08461980133373292), **identical file hash** (sha256 8baab547...2d6f), identical trees, **identical scores on all 13,468 screened DEV1 rows**, and the four stored cascade thresholds reproduced exactly (0.6139080, 0.4128499, 0.3514624, 0.2461150). `results/phone/filter_check.json`. V2 is used.
2. **26 h of history.** The 5 golden series are 9 days (5 min: 2,592 rows; 15 min: 864 rows) and 11 days (15 min: 1,056 rows) long, from the start of each series. Rows with a full 26 h before them: 8,547 of 9,696 (372 of the 438 flagged rows); the first 26 h of each series have less history, exactly as in the PC reference (NaN padding). No longer DEV series were needed.

## Phone and program
Redmi Note 14 Pro (model 24116RACCG), MediaTek MT6789 (Helio G99 Ultra: 2 x Cortex-A76 at up to 2.2 GHz, 6 x Cortex-A55 at up to 2.0 GHz), 11.4 GB RAM, Android 17 (API 37), arm64-v8a, shell user. The CPU governor cannot be read or set without root, so clocks were not controlled. Built with zig 0.13.0 (clang, `-O2`, static musl, aarch64 generic). The stage-1 inputs come from the board's own portable C code (`features.c`, float32); the two unbounded counters are taken from each message; float stage-1 network, 52 window features, 6 relative features, 8 score-history features, the V2 trees and persistence are new C++ in `phone_cli/phone_filter.cpp`. Only the last 314 rows (26 h 5 min at 5 min) of readings, scores and rule flags are kept.

## Message (bytes per day)
9 bytes per reading, every scheduled reading, also when missing: sequence u16, glucose u16 (0.1 mg/dL, 0xFFFF missing), flags u8 (bit 0 = board's int8 score at or above the screener level -50 with a reading present), frozen_run_min u16, since_valid_min u16 (`phone_cli/MESSAGE.md`). **2,592 B/day at 5 min, 864 B/day at 15 min** (payload only; no BLE framing).
Against the current design (escalated windows with 6 h of readings, mean escalation share): 5 min 3,031 B/day, the stream is 439 B/day (14.5%) smaller at 5 min and 186 B/day (27%) larger at 15 min (678 against 864).

Correction of my earlier line: streaming every reading in the old 6-byte format (1,728 B/day at 5 min, 576 at 15 min) IS smaller than the current design (3,031 and 678 B/day); I wrote that it was not. With this message (9 B) it is 2,592 B/day against 3,031 at 5 min (14.5% less) but **864 against 678 at 15 min (27% more)**.

## Decisions against the PC (golden rows: 9,696 rows, 9,657 with a reading; PC = locked float stage 1 + V2 + persistence on the same rows)
The phone gates on the board's flag (int8 model), the PC on the float score at 0.0846. The same program built for the PC (x86) gives identical alarms and identical filter scores in all 6 phone runs (the stage-1 score differs by at most 4.2e-7 between the two builds).

| operating point (false-alarm target) | filter threshold | PC alarms | phone alarms | rows that differ | of which gate difference | of which numerical |
|---|---|---|---|---|---|---|
| 0.1 | 0.6139 | 30 | 30 | 0 (phone only 0, PC only 0) | 0 | 0 |
| 0.2 | 0.4128 | 49 | 51 | 2 (phone only 2, PC only 0) | 1 | 1 |
| 0.3 | 0.3515 | 54 | 57 | 3 (phone only 3, PC only 0) | 1 | 2 |
| 0.5 | 0.2461 | 75 | 76 | 1 (phone only 1, PC only 0) | 1 | 0 |

- **Gate (board flag against PC float screener at 0.0846): 14 of 9,657 rows differ** (board only 6, PC only 8); their float scores lie between 0.0782 and 0.0885 (threshold 0.0846), i.e. the int8 quantisation of the stage-1 model. This is board int8 against PC float; the board against the PC int8 reference has 1 flip (series 2, row 2393, `equivalence_screener.md`).
- Stage-1 score recomputed on the phone differs from the PC float score by at most 1.7e-06.
- Filter score on rows both screen (432): identical on 44, largest difference 0.061. The 95 inputs agree within 5e-5 (largest); the larger score differences come from float32-versus-double rounding on a value that sits exactly on a tree split (e.g. series 4 row 110: window mean 14.85 against 14.850037), which flips one split. The phone code was not changed after seeing this.
- The differing decisions: 0.2 target: series 2 row 2393 (gate, the known flip) and series 4 row 113; 0.3: series 2 row 2393 and series 4 rows 110 and 111; 0.5: series 2 row 2393. All phone-only extra alarms; no alarm is missed.

## Time per decision (microseconds, median / p95 / max; 3 repeats, default scheduling and pinned to the two A76 cores)
Time from message parsed to decision, one process per series, `clock_gettime(CLOCK_MONOTONIC)`. "All readings" = every message (stage-1 update and ring update; the filter runs only on flagged readings). "Flagged" = the 438 flagged readings (stage 1 + 95 inputs + 500 trees + persistence). "Filter part" = 95 inputs + trees + persistence on flagged readings.

| scheduling | repeat | all readings (9,696) | flagged (438) | filter part (438) | peak RSS (kB) |
|---|---|---|---|---|---|
| default | 1 | 1.85 / 7.69 / 3022 | 150 / 277 / 1120 | 140 / 254 / 693 | 412 |
| default | 2 | 1.85 / 10.15 / 2754 | 132 / 266 / 790 | 123 / 252 / 775 | 420 |
| default | 3 | 2.08 / 6.54 / 426 | 139 / 332 / 407 | 130 / 321 / 401 | 412 |
| pinned cpu6-7 (A76) | 1 | 1.85 / 3.46 / 377 | 127 / 200 / 377 | 120 / 183 / 351 | 412 |
| pinned cpu6-7 (A76) | 2 | 1.85 / 3.31 / 603 | 140 / 218 / 603 | 134 / 209 / 599 | 412 |
| pinned cpu6-7 (A76) | 3 | 1.85 / 3.38 / 465 | 145 / 230 / 465 | 135 / 212 / 450 | 412 |

Same program on the PC (x86): flagged median 41, p95 115, max 174 us. Maxima on the phone are single events (Android scheduling and the first message of a process); the flagged median is 127 to 150 us on the phone.

## Memory and file size
Peak resident memory of the process (VmHWM): 412 to 420 kB (VmPeak 712 kB). Model file 255,298 B (the V2 JSON is 1,038,738 B); program 230,744 B stripped (2,971,848 B with debug information); one golden stream file 23,329 B. Data kept: 314-row ring (about 5 kB) plus the model in memory.

## Limits
The message is defined and tested offline; the board firmware does not send it (no Bluetooth built). The stream was built from the golden rows: glucose rounded to 0.1 mg/dL (exact for these rows), flags from the board's stored int8 outputs (`golden_board_B.csv`), the two counters from the PC's stage-1 inputs (the board's C code gives the same values per `c_features_check.md`; not re-measured here). One phone, one set of 5 golden series (seed-1 test persons), 9,657 decisions; clocks not controlled (no root); phone on USB power. Float32 C++ against numpy: small differences at split values are reported, not removed.
