#!/bin/bash
# Rebuilds, from the public datasets, the stored readings that the original working copy kept inside firmware, phone and test files
# (none of them are shipped in this repository, because they are glucose data). Run after the data pipeline (README, steps 1-3) and after the
# models have been trained again (README, "Training the models again"); the trained weights are not shipped. This script itself retrains nothing.
#   firmware/data/golden_raw.bin and firmware_escalation/data/golden_raw.bin   raw readings of the fixed golden set (9,696 windows from 5 test series)
#   results/device/golden_set.csv, data/interim/golden/golden_py.npz           golden set, float features and scores
#   results/device/golden_pc.csv                                               PC int8 reference for the golden set (needs the TensorFlow environment)
#   results/phone/stream_s*.bin, pc_features_s*.npz, pc_reference.csv          phone message streams and PC reference decisions
# make_golden.py also writes firmware/main/stage1_params.h from the saved models (copy it to firmware_escalation/main/).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}; PYTF=${PYTF:-python_tf}   # PYTF = python of the TensorFlow environment (requirements-export.txt)
mkdir -p data/interim/golden firmware/data firmware_escalation/data
$PY scripts/make_golden.py
cp firmware/data/golden_raw.bin firmware_escalation/data/golden_raw.bin
$PYTF scripts/make_golden_int8.py
# the board replay (scripts/device_replay.py, needs the board) writes results/device/golden_board_B.csv, which phone_export.py reads
$PY scripts/phone_export.py
