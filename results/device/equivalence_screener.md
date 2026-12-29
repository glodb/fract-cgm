# Board vs PC int8 decision flips at both thresholds

Rows with a reading: 9657 (Check B, end to end). Source: stored `golden_pc.csv` and `golden_board_B.csv`; no new device run.

| threshold | value | flagged (PC) | flagged (board) | decision flips |
|---|---|---|---|---|
| alarm_cutoff | 0.30357 | 44 | 44 | 0 |
| stage1_target_0.1 | 0.53074 | 29 | 29 | 0 |
| stage1_target_0.2 | 0.36235 | 40 | 40 | 0 |
| stage1_target_0.5 | 0.24510 | 70 | 69 | 1 |
| screener_THR_S | 0.08462 | 437 | 438 | 1 |

Flip rows (golden_id, row, PC int8, board int8): 4,775,-25,-26; 2,2393,-51,-50
