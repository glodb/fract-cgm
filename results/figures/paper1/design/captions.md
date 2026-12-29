# Sources of the design figures (kept here, not in the figures)
Built by `scripts/make_design_figures.py`. Numbers on the figures are read from these files:
- **Fig 6 system:** `results/device/final_device/latency_summary_final.csv`, `energy_estimate_final.csv`, `memory_final.csv`, `results/device/bytes_per_day.csv`, `e20_export.json`; screener threshold `results/e28_screener.json`; stage-1 thresholds `results/final_thresholds.json`; timeout `results/device_timeout.json`; window length `src/stage2.py`.
- **Fig 7 pipeline:** `data/clean/summary.md`, `src/inject.py`, `src/protocol.py`.
- **Fig 8 person groups and locks:** `results/e28_locked.json` (design lock, variants tried), `results/test_pass_lock.json` (test lock).
- **Fig 9 unseen types:** `scripts/run_loto.py`, `results/loto_curve_points.csv`.
- **Fig 10 cross-validation:** `src/cvsets.py`, `results/cv/`.
- **Fig 11 stage 2:** `scripts/stage2_fair.py`, `results/stage2_fair_summary.csv`.
- **Fig 12 device experiment:** `results/device/equivalence.md`, `results/device/equivalence_screener.json`; box text on latency, escalation replay and phone stage: `results/device/FINAL_DEVICE_TABLE.md`, `results/phone/PHONE_SUMMARY.md`.
- **Fig 14 attack-end check:** `results/t1_attack_end_check.md`, `scripts/t1_attack_end_check.py`, `src/inject.py`.
