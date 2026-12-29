# FRACT: Forecast-Residual Attack-and-Fault Cascade for TinyML

**Forecast-Residual Attack-and-Fault Cascade for TinyML**

FRACT detects wrong continuous glucose monitor (CGM) readings, caused by sensor faults or by cyberattacks, on a small device. Stage 1 runs on a microcontroller-class board (ESP32-S3) at every reading: physical rules, window statistics and the error of a tiny forecaster feed a small int8 neural network that raises a flag. Flagged readings are passed to stage 2 on the phone (an XGBoost filter plus a persistence rule), which decides whether to raise the alarm.

This repository holds the code, the locked settings, the tests and the summary results behind Paper 1 (device and evaluation paper). It contains **no glucose data and no trained model weights** (see "Training the models again").

> **Limits.** This is research code, not a medical device and not validated for clinical use. All faults and attacks in the results are **added to real readings by a simulator** (`src/inject.py`); no real attack and no labelled real fault was used. Energy figures are an **estimate from datasheet currents and measured time, not a measurement**. The phone test ran over USB; no Bluetooth link was built.

## Layout

```
src/                  core code: cleaning helpers, splits, the 12 event types (inject*.py), forecaster, stage 1, filter,
                      baselines (Kalman + chi-square, CUSUM, Isolation Forest, autoencoders), evaluation, bootstrap, figure style
scripts/              one script per experiment, table or figure (see "Order" and "Paper item to script to result file")
tests/                pytest unit tests
firmware/             ESP32-S3 stage 1 firmware (ESP-IDF 5.4, esp-tflite-micro 1.4.4): sources and settings only
firmware_escalation/  the firmware build behind the final device table (stage 1 plus the flag-and-packing step)
firmware_rebuilds/    build helper scripts used for the final device builds
phone_cli/            phone test program (C++, static arm64 command-line program run with adb), message definition
results/              locked settings and SUMMARY result files (no per-person files, no model weights)
data/                 only the two summary.md files; the data itself is NOT included
requirements.txt      exact versions of the main environment (Python 3.13.3)
requirements-export.txt  exact versions of the separate TensorFlow environment (int8 export only)
```

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests -q
# only for the int8 export / reference scripts (a second environment):
python3.13 -m venv .venv_tf && .venv_tf/bin/pip install -r requirements-export.txt
```

Firmware and phone builds need the ESP-IDF v5.4 toolchain and, for the phone program, zig 0.13.0 and Android platform-tools (placed in `phone_tools/`, not included). The shell scripts take the repository root from `git rev-parse --show-toplevel` or from `REPO_ROOT`.

## Data and licences

Nothing is included. Get the public datasets from their original sources, **under their own licences**, and put the raw files in `data/raw/`:

| Dataset | Where | Licence as stated in the files I had |
|---|---|---|
| MetaboNet, public tier. The raw file has 15 sources; **13 are used after cleaning (1,818 people)**: Loop 784, IOBP2 332, ReplaceBG 201, Flair 113, DCLP3 112, DCLP5 100, PEDAP 65, CTR3 30, AZT1D 23, HUPA-UCM 22, BrisT1D 19, OhioT1DM 12, SIESTA 5. ShanghaiT1DM (in the raw file) is left out because it is loaded from its own files; T1D-UOM is in the raw file but nobody from it was used, see `results/extra_checks/cleaning_people_per_source_2026-12-29/` | https://metabo-net.org | per source, see the MetaboNet "Data Attribution & Licensing" page. AZT1D, BrisT1D and HUPA-UCM: CC BY 4.0. **SIESTA: CC BY-NC-SA 2.5 AR.** OhioT1DM: public since MetaboNet v1.1 (previously DUA required). The page does not state a licence for the other sources used (Loop, IOBP2, PEDAP, Flair, DCLP3, DCLP5, CTR3, ReplaceBG): check each one at its original source. T1D-UOM: no data used. |
| ShanghaiT1DM / ShanghaiT2DM (loaded from their own files, not from MetaboNet) | Scientific Data 10:35 (2023), figshare collection 10.6084/m9.figshare.c.6310860 | CC BY 4.0 for T1DM (stated by MetaboNet); T2DM is in the same collection, not separately checked |
| CGMacros (PhysioNet), version 1.0.0 | https://physionet.org | CC BY-NC-SA 4.0 (`LICENSE.txt` of the download) |

Expected raw layout: `data/raw/metabonet/metabonet_public.parquet`, `data/raw/shanghai/...` (the two Shanghai folders as downloaded), `data/raw/cgmacros/...` (CSV files only). Never edit the raw files. The insulin scripts (`e32_*.py`) read the MetaboNet file from `experiment_data/metabonet_public.parquet`, so link or copy it there as well.

Stored readings that the original working copy kept inside firmware, phone and test files (the golden set, phone message streams, PC reference outputs) are **not** shipped. `scripts/build_stored_inputs.sh` rebuilds them from the public data once the models have been trained again (next section but one).

## Order of the scripts

1. **Data:** `spool_metabonet.py` (MetaboNet parquet to per-source files) → `make_clean.py` (cleaning, `data/clean/`) → `make_splits.py` (`data/splits/`).
2. **Design phase** (validation and development persons only; test persons are never loaded): `timefix_stage1.py` (stage 1 with and without clock inputs), `e27_build.py` / `e27_eval.py` / `e27_summarise.py`, `e28_improve.py` (screener and XGBoost filter, development 1 and 2), `e30_autoencoder.py` and `e30_sanity.py` (autoencoder baselines), `select_timeout.py` (dropout timeout rule), `compare_forecasters.py`, the insulin checks `e32_*.py` and `e33_*.py`, and the checks `audit_pipeline.py`, `check_timestamp_leak.py`, `check_quantisation_shortcut.py`.
3. **Lock:** `lock_test_pass.py` writes `results/test_pass_lock.json` (code hashes, seeds, person groups, rules) before the test pass. The copy shipped here is the original; it refers to the working repository's commit and file set.
4. **Test pass** (once): `scripts/test_pass.sh 1` then `scripts/test_pass.sh 2`. Chain 1 runs the baselines, stage 1, the matched-false-alarm comparisons, `final_table.py` and `final_summary.py` (main table), the int8 audit (`e20_*.py`), the unseen-type test (`run_loto*.py`, `summarise_loto*.py`) and the 5-fold cross-validation. Chain 2 runs the forecaster comparison and stage 2.
5. **After the test pass:** `final_per_type_ci.py` (per-type intervals), `t1_attack_end_check.py` and `t1_report.py`, `supp_matched.py` and `supp_summarise.py` (15-minute supplement), the extra checks in `results/extra_checks/`.
6. **Device and phone:** `make_golden.py`, `make_golden_int8.py`, `device_replay.py`, `device_compare.py`, `equivalence_screener.py`, `device_latency.py`, `device_final_latency_table.py`, `device_final_table.py`, `device_energy_estimate.py`, `device_bytes_per_day.py`, `device_summary.py`, `phone_export.py`, `phone_compare.py`, `phone_filter_check.py`. The board and phone steps need the hardware.
7. **Tables and figures:** `make_paper_tables.py`, `make_paper_figures.py`, `make_fig2_fig3.py`, `make_design_figures.py`.

`final_table.py` writes per-person alarm counts (`results/final_test_counts.csv.gz`). Those files carry person identifiers and are not shipped; `final_summary.py`, `final_per_type_ci.py` and the extra checks read them, so they need the test pass to be run first.

## Paper item to script to result file

Items are named by content; check the numbering against the manuscript.

| Paper item | Script | Result file(s) |
|---|---|---|
| Datasets after cleaning | `make_clean.py`, `make_paper_tables.py t2` | `data/clean/summary.md`, `results/tables/paper1/table2a_datasets.csv` |
| The 12 event types | `src/inject.py`, `src/inject_config.py`, `make_paper_tables.py t1` | `results/tables/paper1/table1_fault_attack_types.csv` |
| Groups of people | `make_splits.py`, `make_paper_tables.py t2` | `data/splits/summary.md`, `results/tables/paper1/table2b_person_groups.csv` |
| Fig. 1 system and test setup | `make_design_figures.py` (`d1b`) | `results/figures/paper1/design/fig1_system.{png,pdf}` |
| Fig. 2 one example of each type | `make_fig2_fig3.py` | `.../data/fig2_selection.csv` (the picture `fig2_injection_examples.{png,pdf}` shows real glucose traces with added events, so it is **not included**; `make_fig2_fig3.py` redraws it from the data) |
| Main table, all methods at the targets (6.1) | `final_table.py`, `final_summary.py`, `make_paper_tables.py t3` | `results/final_table.csv`, `results/final_diff.csv`, `results/tables/paper1/table3_main_result_5min.csv` |
| Recall against realised false alarms, all methods (Fig. 3) | `make_fig2_fig3.py` | `results/figures/paper1/fig3_recall_vs_fa.{png,pdf}`, `.../data/fig3_rows.csv` (rows of `results/final_table.csv`) |
| Headline comparison, 5 and 15 min | `make_paper_figures.py fig1` | `results/figures/paper1/fig1_headline.{png,pdf}` |
| Recall per type (6.2) | `final_summary.py`, `final_per_type_ci.py`, `make_paper_figures.py fig2` | `results/final_per_type.csv`, `results/final_per_type_ci.csv`, `results/figures/paper1/fig4_per_type.{png,pdf}` |
| Extra check: recall without the two flat-line types | `results/extra_checks/ten_types_without_frozen_hypo_naive_2026-12-28/analyse.py` | same folder: `RESULT.md`, `counts_by_type.csv`, `recall_summary.csv` |
| What stage 2 adds (6.3) | `final_summary.py`, `make_paper_tables.py t3` | `results/final_diff.csv`, `results/tables/paper1/table3b_cascade_gain_5min.csv` |
| Extra check without OhioT1DM and HUPA-UCM test persons | `results/extra_checks/ohio_hupa_after_lock_2026-12-26/recompute.py` | same folder: `RESULT.md`, `recompute_5min.csv` (person identifiers withheld) |
| Where the false alarms come from (6.1): 3 HUPA-UCM people give 1,549 of 3,430 false-alarm episodes (45.2%); the largest one gives 1,298 (37.8%) | `results/extra_checks/hupa_false_alarms_2026-12-26/analyse.py` (reference copy, needs simulator code that is not shipped) | same folder: `RESULT.md`, `false_alarms_by_source.csv` (per-person and per-alarm files not shipped) |
| People per source after cleaning; why 82 people are missing | `results/extra_checks/cleaning_people_per_source_2026-12-29/` | same folder: `persons_per_source.csv`, `RESULT.md` |
| Other development persons (6.4) | `e28_improve.py` | `results/e28_confirm_dev2.csv`, `results/e28_design_dev1.csv`, `results/e28_locked.json` |
| Stage 1, 5-fold cross-validation (6.4) | `run_stage1.py 0..4`, `cv_summary.py` | `results/cv/stage1_ci_pooled.csv`, `results/cv/stage1_by_fold.csv` |
| Types left out of training (6.4) | `run_loto.py`, `summarise_loto.py`, `run_loto_curve.py`, `summarise_loto_curve.py`, `make_paper_tables.py t4`, `make_paper_figures.py fig3` | `results/loto_*.csv`, `results/loto_summary.txt`, `results/tables/paper1/table4_unseen_types.csv`, `results/figures/paper1/fig3_unseen_types.{png,pdf}` |
| Dropout timeout rule (6.5) | `select_timeout.py`, `final_table.py` | `results/device_timeout.json`, `results/device_timeout_grid.csv`, timeout rows of `results/final_table.csv` |
| 15-minute data (6.6) | `final_table.py`, `supp_matched.py`, `supp_summarise.py` | `results/final_table.csv` (sampling_min 15), `results/supp_matched_table.csv` |
| Cost on the board (6.7) | `device_latency.py`, `device_final_latency_table.py`, `device_final_table.py`, `device_energy_estimate.py`, `make_paper_tables.py t5`, `make_paper_figures.py fig4` | `results/device/FINAL_DEVICE_TABLE.md`, `results/device/final_device/`, `results/tables/paper1/table5_device_cost.csv`, `results/figures/paper1/fig4_device.{png,pdf}`, `fig4a_latency.{png,pdf}` |
| Board and PC give the same answers (6.7) | `make_golden.py`, `make_golden_int8.py`, `device_compare.py`, `equivalence_screener.py` | `results/device/equivalence.md`, `results/device/equivalence_screener.{md,json}`, `results/device/escalation_on_board/SUMMARY.md` |
| Phone stage and data per day (6.8) | `phone_export.py`, `phone_compare.py`, `phone_filter_check.py`, `device_bytes_per_day.py` | `results/phone/PHONE_SUMMARY.md`, `results/phone/filter_check.json`, `results/device/bytes_per_day.{csv,md}` |
| Forecaster comparison (6.9) | `compare_forecasters.py`, `test_forecaster.py`, `run_stage1.py` (ablation rows) | `results/forecaster_compare_val.csv`, `results/forecaster_test.csv`, `results/cv/stage1_ci_pooled.csv` |
| Uncertainty inputs (6.9) | `run_uncertainty_gain.py`, `run_gain_cv.py` | `results/uncertainty_gain.csv`, `results/cv/uncertainty_gain.csv` |
| Insulin inputs (6.9) | `e32_*.py`, `e33_*.py` | `results/e32_gain.csv`, `results/e33_gain.csv`, `results/e33_decision.json` |

Locked settings: `results/test_pass_lock.json`, `results/final_thresholds.json`, `results/e28_locked.json`, `results/device_timeout.json`; seeds are in `src/protocol.py` and `src/inject_config.py`. The trained weights themselves are not included, see the next section.

## What was changed when this repository was made from the working copy

See `PROVENANCE.md`.

## Not used in the paper

These parts of the repository are not behind a number or figure of Paper 1 (the paper's own notes list them as left out). They are kept because they ran in the test pass or document how the work was done.

- **Comparison with the rule detector of Baysal et al. (2014):** `src/baysal.py`, `src/baysal_config.py`, `scripts/run_baysal.py`, `scripts/run_pisa_matched.py`, `tests/test_baysal.py`. Two of its settings are placeholders (see the notice at the top of each file), so it is not a faithful copy of their method. Its result files are **not included**.
- **"Band" and other Kalman mixes:** `scripts/run_combo.py`, `scripts/run_combo_cv.py`, `results/combo_*.csv`, `results/cv/combo_*.csv`.
- **Naming the type with stage 2 (1D-CNN, GRU, XGBoost):** `src/stage2.py`, `scripts/run_stage2.py`, `stage2_fair.py`, `tune_stage2_nn.py`, `summarise_stage2*.py`, `results/stage2_*`, and the design figure `fig11_stage2_comparison`.
- **Two sensors on one person (CGMacros):** `src/twosensor.py` (used by `tests/test_baselines.py`).
- **Earlier experiments:** `scripts/e31_round.py`, `e27_build.py`, `e27_eval.py`, `e27_summarise.py`, `results/e27_noclock_*`.
- **Integrity checks (made to check the pipeline):** `scripts/audit_pipeline.py`, `check_quantisation_shortcut.py`, `check_timestamp_leak.py`, `results/audit_report.txt`, `results/quantisation_check.txt`, `results/timestamp_leak_check.*`.
- **Other diagnostics:** `scripts/device_kernel_diag.py`, `scripts/rerun_val_scores.sh`, `results/device/kernel_diagnostic.md`, `results/variant_log_all.csv`.
- **Additional check, attack end:** how the end of an attack event is scored (`scripts/t1_attack_end_check.py`, `t1_report.py`, `results/t1_*`, design figure `fig14_attack_end_check`).
- **Additional check, escalation rate:** recall when only a share of windows is escalated (`scripts/run_escalation.py`, `run_escalation_blocks.py`, `results/escalation_*`).

## Training the models again

**The trained weights are not included**: no model file, no C array with weights, no phone model package. The source datasets have different licence terms (some are non-commercial, share-alike), so the weights are left out of this version. The code that trains and exports them is included, and so are the locked settings (thresholds, seeds, person groups). Tests that need weights do not exist; the one test that needs stored readings and weights (`tests/test_c_features.py`) is skipped with a message.

Do this in a separate working copy: several scripts write result files into `results/`, so `git diff` shows what changed. Retrained weights can differ from the ones behind the paper (library versions, hardware), so compare your summary tables with the shipped ones before you trust a result.

| File that is missing | Made by |
|---|---|
| `results/stage1_models.pt`, `results/forecaster_nets.pt` (stage 1 and the forecaster) | `scripts/run_stage1.py` (set `STAGE1_RERUN_DIR` to write into a scratch folder instead of `results/`) |
| `results/timefix/e28_filter_V2.json` (XGBoost filter) | `scripts/e28_improve.py` (settings in `scripts/final_table.py`) |
| `results/device/stage1_cutoff_int8.tflite` | `scripts/e20_dump.py` (main environment), then `scripts/e20_export.py` (TensorFlow environment, `requirements-export.txt`) |
| `firmware/main/model_data.h`, `firmware_escalation/main/model_data.h` (weights as C arrays) | `scripts/tflite_to_c_array.py results/device/stage1_cutoff_int8.tflite firmware/main/model_data.h`, then copy to `firmware_escalation/main/` |
| `firmware/main/stage1_params.h`, `firmware_escalation/main/stage1_params.h` (scaler, forecaster weights, rate limits) | `scripts/make_golden.py` (writes the first; copy to the second) |
| `results/e30/ae_small.pt`, `ae_large.pt`, `ae_*_int8.tflite` (autoencoder baselines) | `scripts/e30_dump.py`, `scripts/e30_autoencoder.py`, then `scripts/e30_export.py` (TensorFlow environment) |
| `results/phone/model.bin`, `results/phone/filter_retrained.json` | `scripts/phone_export.py`; `scripts/phone_filter_check.py` |

The order is the one in "Order of the scripts": data, splits, then training, then the rest. Scripts that load a missing weight file stop with a file-not-found error.

## Licence, third-party code and citation

- **Code, scripts, tests, firmware and phone sources, documentation, summary results and figures: MIT** (`LICENSE`, Copyright (c) 2026 Aafaq Zahid).
- **Model weights: not included** (see above). Raw data: not included.
- **Code copied from other projects: none found** (searched for copyright, licence and "adapted from" notes in all sources). Methods are re-implemented from the literature and cited in the code (for example Tosun et al. for the Kalman and chi-square baseline, Baysal et al. 2014 for the compression rules, Facchinetti et al. 2016 for the compression model). The parts of the build that come from other projects are **dependencies that you install, not copied code**: see `THIRD_PARTY.md`.
- **Citation:** *FRACT: Forecast-Residual Attack-and-Fault Cascade for TinyML*, version 1.0.0, DOI [10.5281/zenodo.25745881](https://doi.org/10.5281/zenodo.25745881) (`CITATION.cff`).
- **How this code was written:** the code was written with the help of Claude Code (Anthropic) and checked by the author.
