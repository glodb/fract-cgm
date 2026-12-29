# Board-to-phone message (paper 1, phone stage test)

One message per scheduled reading, sent also when the reading is missing. 9 bytes, little endian. The session starts with one byte: the sampling step in minutes (5 or 15).

| bytes | field | meaning |
|---|---|---|
| 0-1 | seq (u16) | reading counter of the session (wraps at 65,536; the phone adds the wrap) |
| 2-3 | glucose (u16) | mg/dL x 10 (0.1 mg/dL units); 0xFFFF = reading missing |
| 4 | flags (u8) | bit 0 = suspicious: the board's int8 stage-1 score is at or above the screener level (-50, THR_S 0.0846) and a reading is present. Other bits 0 |
| 5-6 | frozen_run_min (u16) | the board's counter: minutes of the current run of identical readings (stage-1 input no. 6) |
| 7-8 | since_valid_min (u16) | the board's counter: minutes since the last valid reading (stage-1 input no. 7) |

Why these fields: the phone recomputes the 27 stage-1 inputs and the float stage-1 score of EVERY reading from the last 2 hours of readings plus the two counters (the only two inputs whose lookback has no limit), keeps 26 h of readings and scores (314 rows) for the filter's 12-h window, 24-h glucose and score statistics and the previous row's decision, and runs the XGBoost filter and the persistence rule only on flagged readings.

Bytes per day: 288 readings x 9 B = 2,592 B (5 min); 96 x 9 B = 864 B (15 min). Application payload only; no BLE framing.
