"""One evaluation protocol for EVERY stage (baselines, Baysal, stage 1, stage 2, cascade, ablations), so all tables
compare methods on the same events. Change here, never in individual scripts."""
SPLIT = "split2_patients_s0"          # unseen patients (seed 0)
TRAIN_PER_SOURCE, TEST_PER_SOURCE = 8, 8
MAX_DAYS = 14
TRAIN_PICK_SEED, TEST_PICK_SEED = 0, 1
EVAL_SEEDS = tuple(range(1, 11))      # injection seeds for the TEST series (same 10 seeds for every method)
TUNE_SEED = 100                       # injection seed for TRAIN-side tuning data (never used for test)
BOOT_N, BOOT_SEED = 2000, 0           # patient-level bootstrap

# ---- stage-1/2 learned models (train / val are persons from the same split; test is unchanged above)
NN_TRAIN_PER_SOURCE = 24              # train persons per source for learned models
NN_VAL_PER_SOURCE = 8                 # val persons per source (early stopping, alert threshold, uncertainty calibration)
NN_TRAIN_INJ_SEEDS = (100, 101)       # train-side injection seeds
NN_VAL_INJ_SEED = 200
VAL_PICK_SEED = 2
ALERT_TARGET_FA_PER_DAY = 0.5         # alert threshold = lowest threshold with val false alarms/day <= this
ESCALATION_RATES = (0.10, 0.20, 0.30)
