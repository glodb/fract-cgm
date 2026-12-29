# Why Loop loses 61 and ReplaceBG 7 people in cleaning (read-only finding, 2026-12-26)

Loop 845 -> 784 persons, ReplaceBG 208 -> 201, T1D-UOM 14 -> 0 (82 persons in all).
Cause: every reading of these persons has `cgm_device` = missing (61 of 61 Loop persons, 7 of 7 ReplaceBG persons, all of T1D-UOM). `src/loaders.py:108`,
`x.groupby(["id", "cgm_device"], sort=False, observed=True)`, drops groups whose key is missing (pandas default), so these persons produce no frame, get no line in
`data/clean/removed_log.csv` (0 lines for the 68 lost Loop/ReplaceBG persons) and never reach `make_clean.py`'s coverage filter. Not a coverage or sampling-rate decision.
Rows lost: Loop 6,116,651 of 84,635,007; ReplaceBG 303,983 of 13,700,414. Nothing was changed; the locked data and results are as they were.
