#!/bin/bash
# THE SINGLE TEST PASS. Everything that touches the test persons runs from here, once, after results/test_pass_lock.json exists.
# Restartable: every finished step leaves data/interim/testpass/<step>.done and is skipped on the next start, so after a shutdown just run it again:
#     scripts/test_pass.sh 1      (chain 1: baselines, stage 1, cascade table, int8 audit, unseen types, cross-validation)   [run chain 1 first]
#     scripts/test_pass.sh 2      (chain 2: forecaster comparison, stage 2 CNN/GRU/XGBoost; waits for stage 1 of chain 1)
# A step that was interrupted starts again from its beginning. Logs: results/logs/rerun/<step>.log, progress: results/logs/rerun/testpass_progress_<chain>.txt
cd "$(dirname "$0")/.."; L=results/logs/rerun; PY=.venv/bin/python; D=data/interim/testpass; mkdir -p $D; CH=$1
[ -f results/test_pass_lock.json ] || { echo "no lock file: run scripts/lock_test_pass.py first"; exit 1; }
step() { name=$1; shift; [ -f $D/$name.done ] && return 0; echo "[$(date +%T)] start $name" >> $L/testpass_progress_$CH.txt; "$@" > $L/$name.log 2>&1 || { echo "[$(date +%T)] FAILED $name" >> $L/testpass_progress_$CH.txt; exit 1; }; touch $D/$name.done; echo "[$(date +%T)] done  $name" >> $L/testpass_progress_$CH.txt; }
if [ "$CH" = 1 ]; then
  step baselines $PY -W ignore scripts/run_baselines.py
  step baysal $PY -W ignore scripts/run_baysal.py
  step stage1_single $PY -W ignore scripts/run_stage1.py
  touch data/interim/STAGE1_SINGLE_DONE
  step matched $PY -W ignore scripts/run_matched.py
  step pisa_matched $PY -W ignore scripts/run_pisa_matched.py
  step forecaster_test $PY -W ignore scripts/test_forecaster.py
  step uncertainty_gain $PY -W ignore scripts/run_uncertainty_gain.py
  step escalation_blocks $PY -W ignore scripts/run_escalation_blocks.py
  step baselines_matched $PY -W ignore scripts/run_baselines_matched.py
  step baselines_matched_timeout env DEVICE_TIMEOUT=on FIXED_THRESHOLDS=results/baseline_matched_thresholds.csv $PY -W ignore scripts/run_baselines_matched.py
  step combo $PY -W ignore scripts/run_combo.py data/interim
  step final_table nice $PY -W ignore scripts/final_table.py
  step final_summary $PY -W ignore scripts/final_summary.py
  step e20_dump $PY -W ignore scripts/e20_dump.py
  step e20_export .venv_tf/bin/python -W ignore scripts/e20_export.py
  step e20_eval $PY -W ignore -u scripts/e20_eval.py
  step loto $PY -W ignore scripts/run_loto.py all
  step loto_summary $PY -W ignore scripts/summarise_loto.py
  step loto_curve $PY -W ignore scripts/run_loto_curve.py
  step loto_curve_summary $PY -W ignore scripts/summarise_loto_curve.py
  for k in 0 1 2 3 4; do step stage1_fold$k $PY -W ignore scripts/run_stage1.py $k; done
  step cv_summary $PY -W ignore scripts/cv_summary.py
  step matched_cv $PY -W ignore scripts/run_matched_cv.py
  step gain_cv $PY -W ignore scripts/run_gain_cv.py
  step baselines_matched_cv $PY -W ignore scripts/run_baselines_matched.py cv
  step combo_cv $PY -W ignore scripts/run_combo_cv.py
  touch data/interim/CHAIN1_DONE
else
  step compare_forecasters $PY -W ignore scripts/compare_forecasters.py
  while [ ! -f data/interim/STAGE1_SINGLE_DONE ]; do sleep 30; done
  step stage2_final $PY -W ignore scripts/stage2_fair.py final
  step stage2_summary $PY -W ignore scripts/summarise_stage2_fair.py
  touch data/interim/CHAIN2_DONE
fi
