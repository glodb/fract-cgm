# Paper 1: exact method definitions (source for the equations)

Source: read-only report of the author's Claude Code on the locked paper 1 code, pasted by the author in the project chat on 23 Dec 2026 (message ending ...qEesoS). Not re-read from the code here. File:line references are the report's.

## Forecaster and residual (src/forecaster.py)
- History: last 60 min of consecutive readings, complete and regular. 5 min: 12 inputs = 11 values (g[t-N..t-2] - g[t-1])/50 and g[t-1]/100. 15 min: 4 inputs, same form.
- MLP in-16-8-1. Forecast = g[t-1] + 50*net(x). Clean train and val series, Huber delta 0.2, 15 epochs, seed 0.
- fc_res = clip((observed - forecast)/10, -10, 10); 0 without a complete history. The history is the observed, possibly attacked stream.
- fc_ok = 1 if a forecast existed; fc_absmax60 = max |fc_res| over 60 min; fc_mean60 = mean fc_res over 60 min.

## 27 stage 1 inputs (scripts/run_stage1.py:64-65)
- Rules (7): r_range (<=40 or >=400); r_rate (|rate| above 0.999 quantile of clean train rates: 7.4 mg/dL/min at 5 min, 3.84 at 15 min); rate_abs (|rate| / that limit); frozen_run_min; r_frozen; r_pisa (rate < -2 and (previous rate > 0 or drop more than 1.5x the previous rate)); since_valid_min.
- Window (16, on carried-forward glucose): g, dev120 (g - mean120), maxjump60, miss60, valid60, step_norm (step/15), and mean, std, min, max, slope over 30 and 120 min.
- Forecaster (4): fc_res, fc_absmax60, fc_mean60, fc_ok.
- Scaling: (x-mu)/sd, clipped to +-6, NaN -> 0.

## Stage 1 decision (src/stage1_models.py:10-23)
- 27-32-16-1, ReLU, 1,441 parameters, sigmoid output p. Label 1 for readings inside any event; drift rows dropped from training. Alarm if p >= threshold; missing readings are not scored.
- THREE thresholds: 0.0846 = screener inside the cascade (event recall near 0.55 on FILT); 0.245 to 0.531 = stage 1 alone at the operating points, set on DEV1; 0.3036 = cutoff in stage1_config.json (validation, <= 0.5 false alarms/day).

## XGBoost filter: 95 inputs (src/cascade.py:68, :92)
- 27 raw stage 1 inputs; p_stage1; 52 window features over 12 h (11 statistics each for 1, 3, 6, 12 h, run length, last value, four lags, two second differences); 6 relative features (glucose, 60-min mean, min, max relative to the person's past-only 24 h median and IQR, plus that median and IQR); step_norm (a second copy); 8 score-history features.
- Trained on screened rows only (p >= 0.0846, valid, not drift); label = inside a non-drift attribution window. Depth 4, 500 trees, lr 0.1, subsample 0.8, colsample 0.8, seed 0.

## Persistence (src/cascade.py:56-61)
- Alarm at a row only if this row AND the previous row of the same series both pass the filter threshold. The filter sees screened rows only, so a gap or an unscreened row breaks the chain. The first reading of a run never alarms. Threshold per operating point set on DEV1.

## Injected events (src/inject.py, src/inject_config.py), 12 types
- 70% of days clean, 1-3 events on the others; clipped to 40-400; rounded to sensor resolution; uniform onsets except coupled types.
- pisa: P log-normal(3.17, 0.57), D log-normal(3.19, 0.42), tau gamma(2.35, 4.81), correlated; lasts D + 5 tau; night-weighted; 7.5% upward.
- frozen U(30,180) min. dropout U(15,240) min. noise_spike U(30,120) min: half 1-4 spikes of +-U(40,100), half burst with sd U(5,20). drift 2-5 days, multiplicative ramp to +-5-20%.
- bias U(60,360) min, +-10/20/40. ramp U(60,360) min, +-U(0.1,1.0) mg/dL/min, linear from zero. replay U(60,180) min copied from U(180,1440)+d min earlier. delay U(60,240) min, shift U(15,45) min.
- stealthy_meal: proxy = rise >= 30 mg/dL in 60 min; onset U(0,120) min after it; lasts 60 + U(0,60) min; bias U(10,25).
- hypo_masking_naive: low segment (<70, extended while <80, plus 15 min margin) set to max(true, floor), floor U(85,110). hypo_masking: same segment shifted up as a whole so its minimum reaches the floor, ramped in and out.

## Metrics (src/evaluate.py)
- Detected: at least one alarm in [start, min(end + 30 min, start + 60 min)]. Recall = sum detected / sum events, pooled over all types (count-weighted, includes drift and dropout). CI: person-level bootstrap, 2000 draws.
- False alarm episode: alarm readings within 30 min of each other are merged, pieces of at most 60 min; false if it overlaps no attribution window ([start, end + 30 min] for events up to 6 h; only the 60-min detection window for longer ones). Rate = sum of false episodes / sum of patient-days (unique calendar dates).

## State truthfully in the paper
- r_frozen fires at a run >= 30 min minus one step: 6 identical readings at 5 min, 2 at 15 min. Not "30 min".
- The lock hashes code and design, not trained weights; the weights were written by the test pass after the lock (23:24-23:35, lock 23:19). Only scripts/make_experiment_log.py changed since the lock.
- 12 event types (CLAUDE.md still says 11). stage1_config.json lists the older feature set with Kalman columns, not the deployed 27.
- r_pisa stays off when the previous rate is exactly 0.

## Open
- Which threshold did the ESP32 build and the bytes-per-day escalation share (6.9% / 12.6%) use? The cascade results use 0.0846.
