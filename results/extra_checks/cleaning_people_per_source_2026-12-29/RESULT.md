# People per MetaboNet source, before and after cleaning (read only, 2026-12-29)

Counted from the person-id and sensor-type (`cgm_device`) columns of the per-source files made by `spool_metabonet.py`; no glucose column was opened. After cleaning: `data/splits/days.parquet`.

- The raw file has 15 sources and 1,912 people. 13 sources and 1,818 people are used after cleaning.
- ShanghaiT1DM (12 people) is excluded in `make_clean.py` (`EXCLUDE_SOURCES`, logged in `removed_log.csv`) because it is loaded from its own raw files.
- T1D-UOM (14 people) has no sensor type recorded for any reading, so the loader (`src/loaders.py`, `groupby(["id","cgm_device"])`, which drops missing keys) produced no data for it. Nobody from T1D-UOM was used. This is a side effect of the loader, not a decision, and it left no line in `removed_log.csv`.
- Same cause for 82 people: Loop 61, ReplaceBG 7, T1D-UOM 14 = 82 people with sensor type missing for every reading. No other reason removes anyone: every other person in the file is in the cleaned data (day-level coverage removals never removed a whole person).
- 1,912 - 12 (duplicate source) - 82 (sensor type missing) = 1,818.
- Note: the ShanghaiT1DM people also have the sensor type missing, so the loader would have dropped them anyway. The 94 people with missing sensor type in `persons_per_source.csv` = 82 + 12.
- Not explained: `results/e32_source_table.csv` counts Loop 846 and ReplaceBG 209 (one more each than here); it is a different count made for the insulin audit.
- `data/clean/summary.md` lists 1,818 patients and 1,820 patient-device series (two people have two sensors); 1,820 is not a people count.
