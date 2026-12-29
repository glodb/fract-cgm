# Expected from the PC (written before the board ran)

Written 2026-12-23T19:09:46. Level: int8 score >= -50 (THR_S 0.084620 from `results/final_thresholds.json`, output scale/zero point from `results/device/e20_export.json`).
PC decision = PC int8 reference (`results/device/golden_pc.csv`, TFLite int8 interpreter). Payload as in `scripts/device_bytes_per_day.py`, details in `code/escalation_spec.py`.

- rows: 9696 golden rows, 9657 with a reading
- **sent windows (PC): 437**; **payload bytes (PC): 52792**
- by sampling rate: {"5": {"windows": 295, "bytes": 44840, "share_of_scored": 0.03806942831333075}, "15": {"windows": 142, "bytes": 7952, "share_of_scored": 0.07442348008385745}}
- per series: {"0": {"step": 5, "windows": 104, "bytes": 15808}, "1": {"step": 15, "windows": 38, "bytes": 2128}, "2": {"step": 5, "windows": 113, "bytes": 17176}, "3": {"step": 5, "windows": 78, "bytes": 11856}, "4": {"step": 15, "windows": 104, "bytes": 5824}}
- per-window payloads (length, CRC-32, SHA-256): `expected_payloads_from_pc.csv`
