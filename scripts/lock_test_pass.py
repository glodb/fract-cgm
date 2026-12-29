"""Writes results/test_pass_lock.json: the design that is frozen BEFORE the single test pass (code hashes, git commit, seeds, person groups, rules, variant counts).
After this file exists, nothing may be chosen with test persons. Also stores a copy of the code (results/archive/test_pass_lock_code.tar.gz)."""
import hashlib, json, subprocess, glob, os, tarfile, datetime
import pandas as pd
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
files = sorted(glob.glob("src/*.py") + glob.glob("scripts/*.py") + glob.glob("scripts/*.sh") + ["results/stage2_best.json", "results/device_timeout.json", "results/e30/ae_thresholds.json", "results/e30/ae_small.pt", "results/e30/ae_large.pt", "results/e32_gain.csv", "results/e33_decision.json", "results/e32_insulin_rule.md"])
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); dirty = subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout.count("\n")
vl = pd.read_csv("results/variant_log_all.csv"); n_tune = len(pd.read_csv("results/stage2_tuning.csv"))
lock = dict(
    locked_at=datetime.datetime.now().isoformat(timespec="seconds"), git_commit=commit, uncommitted_files=dirty, file_sha256={f: sha(f) for f in files},
    statement="No test person was used to choose, tune or threshold anything before this file was written. Thresholds come from validation-role persons (DEV1), training-role persons (FILT) or validation persons; see design.",
    design=dict(
        injections="src/inject.py with INJECT_UNIFORM=on (onsets uniform in time of day except pisa, stealthy meal, hypo masking, documented); 12 types; test injection seeds 1-10",
        stage1="clock-free (27 inputs, src/stage1_features.py STAGE1_CLOCK=off), 1,441 parameters, trained by scripts/run_stage1.py (seed 0), threshold = lowest validation threshold with FA <= 0.5/day",
        cascade="screener = stage-1 score above the threshold giving event recall ~0.55 on FILT persons (training-role group 1, seeds 110/111); XGBoost filter V2 (depth 4, 500 trees, lr 0.1, subsample 0.8, colsample 0.8, seed 0) with persistence (two consecutive readings); alarm thresholds at 0.1/0.2/0.3/0.5 FA per day set on DEV1 (validation-role group 1, inj seed 300)",
        autoencoders="E30 small (about 1.6k parameters) and large (about 9.4k) dense autoencoders trained on clean windows of FILT persons; thresholds locked on DEV1 in results/e30/ae_thresholds.json",
        other_baselines="Kalman + chi-square, CUSUM, Isolation Forest: thresholds set on DEV1 by the same rule; rules only and Baysal at their fixed settings",
        timeout="device-level dropout timeout (results/device_timeout.json: 60 min at 5 min sampling, 30 min at 15 min) applied identically to every method, reported in a separate column",
        columns="recall within 60 min (headline), recall detected at any time during the event (+30 min grace; secondary), false alarms per patient-day; operating points 0.1, 0.2, 0.3, 0.5; 5 and 15 min separate; 95% patient bootstrap",
        insulin="NOT adopted. E32 (stage 1) and E33 (stage-2 filter, pre-declared rule: adopt only if the 95% CI of the recall gain at 0.2 FA/day is above zero; gain -0.002 [-0.010,+0.006]) are negative results; the test pass uses no insulin or carbohydrate input",
        stage2="scripts/stage2_fair.py final: XGBoost, 1D-CNN and GRU with the configurations in results/stage2_best.json (chosen on validation persons only), 5 training seeds; window-level comparison table. Validation AUROC (tuning) was marginally higher for CNN/GRU than for XGBoost; XGBoost is kept in the cascade filter because it is small, needs no GPU and gave equal results on DEV groups; the CNN/GRU rows are reported for comparison",
        person_groups=dict(FILT="training-role group 1 (24 per source), inj seeds 110/111", DEV1="validation-role group 1, inj seed 300", DEV2="validation-role group 2, inj seed 301 (used once, E28)", DEV_E31="training-role group 2, inj seed 400 (E31 round A)", original_validation="validation-role group 0 (E27, E29, early stopping, timeout choice)")),
    variants_tried=dict(stage2_tuning_grid_points=n_tune, variant_log_rows=len(vl), note="results/variant_log_all.csv lists E28, E30, E31, E32, E33 variants (E32: 5 stage-1 variants x 3 seeds + 4 insulin-action durations + 3 forecasters; E33: 3 filter arms x 3 seeds); E27 variants are in results/e27_noclock_variant_log.csv; E29 trained 6 stage-1 models (clock/no clock x 3 seeds)"),
    limitations_to_state=["overall recall stays near 0.3 at low false-alarm rates", "several attack types are not detected (ramp, shape-preserving hypo masking, stealthy meal, delay, drift)", "attacks are simulated injections, not real attacks"])
json.dump(lock, open("results/test_pass_lock.json", "w"), indent=1)
with tarfile.open("results/archive/test_pass_lock_code.tar.gz", "w:gz") as t:
    for f in files: t.add(f)
print("locked", lock["locked_at"], "git", commit[:8], "uncommitted", dirty, "files hashed", len(files))
