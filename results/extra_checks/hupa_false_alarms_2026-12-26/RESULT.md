# Where the false alarms come from (6.1), cascade at target 0.2, 5-min test persons, timeout off, seeds 1-10

Numbers are read from the saved per-person output of the original project (`fa_per_person.csv`, 78 test persons, column `fa_mine`); nothing was re-run. Person identifiers are withheld here.
The script `analyse.py` produced that output on 2026-12-26 and checked that per person the episode count equals `results/final_test_counts.csv.gz`.

- All false-alarm episodes: 3,430.
- HUPA-UCM, 3 test persons: 1,549 of 3,430 = 45.2%.
- The largest single HUPA-UCM person: 1,298 of 3,430 = 37.8%.
- Per source: `false_alarms_by_source.csv`.
