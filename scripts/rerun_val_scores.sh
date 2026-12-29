#!/bin/bash
# Re-trains stage 1 for CV folds (deterministic: test scores are identical to the published ones) only to store validation scores
# with series/row index in data/interim/rerun/fold<k>/. Used by scripts/run_combo_cv.py.
cd "$(dirname "$0")/.."
for k in 0 1 2 3 4; do
  STAGE1_RERUN_DIR=data/interim/rerun/fold$k .venv/bin/python -W ignore scripts/run_stage1.py $k > data/interim/rerun/fold$k.log 2>&1
done
echo done > data/interim/rerun/DONE
