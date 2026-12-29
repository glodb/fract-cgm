# T1 attack-ending check (DEV1 only; no test persons, no training, no model change)

Script: `scripts/t1_attack_end_check.py` (reuses the E28 pipeline code unchanged), report `scripts/t1_report.py`. Data: DEV1 = validation-role persons group 1, injection seed 300 (the E28 design set); DEV2 not used (confirmation was run once). Locked stage 1 (clock-free retrain), locked filter design V2p with persistence, locked E28 thresholds from `results/e28_locked.json`; device timeout off. Sanity check: the per-event counts reproduce the logged E28 DEV1 counts exactly (466 events; detected 151 / 112 / 125 / 94 for cascade@0.2, stage 1@0.2, cascade@0.1, stage 1@0.1; `results/logs/t1_run.log`).

## 1. How each event ends in `src/inject.py`

Last column: median absolute offset (observed minus true, mg/dL) on the last event row and on the next row, measured on the DEV1 events (`results/t1_end_jump_size.csv`).

| type | lines | ending | median offset, last row | next row | events |
|---|---|---|---|---|---|
| pisa | 130-144 (curve 139) | GRADUAL: filter decay over 5 tau after the pulse, offset about 0.7% of peak at the last row | 0.0 | 0.0 | 44 |
| frozen | 160-167 (165) | SUDDEN: held value reverts to the true value at the next row | 28.0 | 0.0 | 37 |
| dropout | 170-177 (175) | SUDDEN resumption: NaN run, readings come back at the true value (no offset to jump) | - | - | 0 |
| noise_spike | 180-196 (189, 193) | NO PERSISTENT OFFSET: zero-mean noise or isolated spikes simply stop | 3.5 | 0.0 | 48 |
| drift | 199-218 (215) | SUDDEN: offset grows linearly to 5-20% over 2-5 days, then drops to 0 (end never scored: only first 60 min count) | 15.0 | 0.0 | 19 |
| bias | 222-231 (228) | SUDDEN: constant offset of 10/20/40 mg/dL removed at once | 20.0 | 0.0 | 45 |
| ramp | 233-242 (239) | SUDDEN: offset has grown by 0.1-1 mg/dL/min for 60-360 min, then drops to 0 (largest jump) | 76.4 | 0.0 | 48 |
| replay | 244-257 (253) | SUDDEN: replayed old segment switches back to the live trace | 50.4 | 0.0 | 36 |
| delay | 259-268 (265) | SUDDEN, size = glucose change over the 15-45 min shift | 10.0 | 0.0 | 48 |
| stealthy_meal | 282-297 (291) | SUDDEN: constant 10-25 mg/dL offset removed at once | 18.0 | 0.0 | 57 |
| hypo_masking_naive | 299-319 (317) | CONTINUOUS: max(true, floor) equals the true value at the edges (plateau version) | 0.0 | 0.0 | 13 |
| hypo_masking | 322-343 (340-341) | RAMPED over the 15-min margin, small residual step on the last row (shape-preserving version) | 13.0 | 0.0 | 15 |

Eight of the twelve types end with a sudden return to the true value (frozen, dropout, drift, bias, ramp, replay, delay, stealthy meal); noise has no offset to remove. Pisa, plateau hypo masking and shape-preserving hypo masking return gradually or continuously.

## 2. Recall per type, as counted now and counting only alarms before the event ends

CUR = alarm in [start, min(end+30 min, start+60)] (`src/evaluate.py:101-104`). LE = alarm in [start, min(end, start+60)]. LT = strictly before the last manipulated row (sensitivity). Differences are LE/LT minus CUR, 95% patient-level bootstrap CI (2000 draws, seed 0); an alarm window can only shrink, so the difference is never positive. 'Only after end' = events that CUR counts as caught and LE does not.

### cascade@0.2

| type | events | CUR recall [95% CI] | LE recall | LE - CUR [95% CI] | LT - CUR [95% CI] | events caught only after end |
|---|---|---|---|---|---|---|
| ALL (no drift) | 446 | 0.336 [0.293, 0.379] | 0.332 | -0.004 [-0.011, +0.000] | -0.007 [-0.015, +0.000] | 2 |
| bias | 46 | 0.283 [0.159, 0.415] | 0.283 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| delay | 49 | 0.245 [0.111, 0.380] | 0.245 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| drift | 20 | 0.050 [0.000, 0.174] | 0.050 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| dropout | 44 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| frozen | 38 | 0.842 [0.711, 0.946] | 0.842 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking | 15 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking_naive | 14 | 0.929 [0.750, 1.000] | 0.929 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| noise_spike | 50 | 0.680 [0.554, 0.787] | 0.660 | -0.020 [-0.061, +0.000] | -0.020 [-0.061, +0.000] | 1 |
| pisa | 45 | 0.244 [0.113, 0.389] | 0.222 | -0.022 [-0.077, +0.000] | -0.044 [-0.122, +0.000] | 1 |
| ramp | 50 | 0.060 [0.000, 0.128] | 0.060 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| replay | 37 | 0.676 [0.524, 0.821] | 0.676 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| stealthy_meal | 58 | 0.121 [0.036, 0.210] | 0.121 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |

### stage1_alone@0.2

| type | events | CUR recall [95% CI] | LE recall | LE - CUR [95% CI] | LT - CUR [95% CI] | events caught only after end |
|---|---|---|---|---|---|---|
| ALL (no drift) | 446 | 0.249 [0.210, 0.286] | 0.242 | -0.007 [-0.015, +0.000] | -0.009 [-0.018, -0.002] | 3 |
| bias | 46 | 0.087 [0.020, 0.175] | 0.087 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| delay | 49 | 0.163 [0.062, 0.283] | 0.163 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| drift | 20 | 0.050 [0.000, 0.174] | 0.050 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| dropout | 44 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| frozen | 38 | 0.895 [0.781, 0.975] | 0.895 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking | 15 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking_naive | 14 | 0.929 [0.750, 1.000] | 0.929 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| noise_spike | 50 | 0.540 [0.405, 0.674] | 0.540 | +0.000 [+0.000, +0.000] | -0.020 [-0.061, +0.000] | 0 |
| pisa | 45 | 0.156 [0.054, 0.280] | 0.133 | -0.022 [-0.077, +0.000] | -0.022 [-0.077, +0.000] | 1 |
| ramp | 50 | 0.040 [0.000, 0.100] | 0.040 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| replay | 37 | 0.432 [0.274, 0.613] | 0.378 | -0.054 [-0.138, +0.000] | -0.054 [-0.138, +0.000] | 2 |
| stealthy_meal | 58 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |

### cascade@0.1

| type | events | CUR recall [95% CI] | LE recall | LE - CUR [95% CI] | LT - CUR [95% CI] | events caught only after end |
|---|---|---|---|---|---|---|
| ALL (no drift) | 446 | 0.280 [0.236, 0.324] | 0.276 | -0.004 [-0.011, +0.000] | -0.013 [-0.026, -0.003] | 2 |
| bias | 46 | 0.152 [0.062, 0.256] | 0.152 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| delay | 49 | 0.184 [0.080, 0.295] | 0.184 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| drift | 20 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| dropout | 44 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| frozen | 38 | 0.816 [0.659, 0.939] | 0.816 | +0.000 [+0.000, +0.000] | -0.053 [-0.119, +0.000] | 0 |
| hypo_masking | 15 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking_naive | 14 | 0.857 [0.625, 1.000] | 0.857 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| noise_spike | 50 | 0.620 [0.479, 0.756] | 0.600 | -0.020 [-0.061, +0.000] | -0.020 [-0.061, +0.000] | 1 |
| pisa | 45 | 0.222 [0.094, 0.357] | 0.200 | -0.022 [-0.077, +0.000] | -0.067 [-0.154, +0.000] | 1 |
| ramp | 50 | 0.040 [0.000, 0.102] | 0.040 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| replay | 37 | 0.541 [0.364, 0.717] | 0.541 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| stealthy_meal | 58 | 0.052 [0.000, 0.132] | 0.052 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |

### stage1_alone@0.1

| type | events | CUR recall [95% CI] | LE recall | LE - CUR [95% CI] | LT - CUR [95% CI] | events caught only after end |
|---|---|---|---|---|---|---|
| ALL (no drift) | 446 | 0.209 [0.174, 0.242] | 0.206 | -0.002 [-0.007, +0.000] | -0.004 [-0.011, +0.000] | 1 |
| bias | 46 | 0.043 [0.000, 0.118] | 0.043 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| delay | 49 | 0.122 [0.029, 0.229] | 0.122 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| drift | 20 | 0.050 [0.000, 0.174] | 0.050 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| dropout | 44 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| frozen | 38 | 0.842 [0.722, 0.943] | 0.842 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking | 15 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| hypo_masking_naive | 14 | 0.929 [0.750, 1.000] | 0.929 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| noise_spike | 50 | 0.520 [0.383, 0.660] | 0.500 | -0.020 [-0.073, +0.000] | -0.040 [-0.100, +0.000] | 1 |
| pisa | 45 | 0.089 [0.000, 0.196] | 0.089 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| ramp | 50 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| replay | 37 | 0.270 [0.136, 0.432] | 0.270 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |
| stealthy_meal | 58 | 0.000 [0.000, 0.000] | 0.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 |

### Types that drop by 0.05 or more

- stage1_alone@0.2, replay: LE - CUR -0.054 [-0.138, +0.000], LT - CUR -0.054 (CUR 0.432, LE 0.378; 2 of 37 events)
- cascade@0.1, frozen: LE - CUR +0.000 [+0.000, +0.000], LT - CUR -0.053 (CUR 0.816, LE 0.816; 0 of 38 events)
- cascade@0.1, pisa: LE - CUR -0.022 [-0.077, +0.000], LT - CUR -0.067 (CUR 0.222, LE 0.200; 1 of 45 events)

## 3. Share of true alarms that start within 15 minutes after the event ends

A true alarm = alarm episode overlapping an event's attribution window (`src/evaluate.py:106-110`). 'Within 15 min' = first reading of the episode is after the event end and at most 15 min later; 'after end (any)' includes the full 30-min grace. CI: patient-level bootstrap.

### cascade@0.2

| type | true alarms | start within 15 min after end [95% CI] | start after end (any, up to 30 min) |
|---|---|---|---|
| ALL | 313 | 0.246 [0.198, 0.292] | 0.345 |
| bias | 32 | 0.344 [0.242, 0.452] | 0.469 |
| delay | 20 | 0.300 [0.125, 0.500] | 0.400 |
| drift | 2 | 0.000 [0.000, 0.000] | 0.000 |
| frozen | 65 | 0.092 [0.033, 0.152] | 0.169 |
| hypo_masking_naive | 17 | 0.000 [0.000, 0.000] | 0.059 |
| noise_spike | 50 | 0.120 [0.027, 0.222] | 0.200 |
| pisa | 12 | 0.083 [0.000, 0.333] | 0.167 |
| ramp | 50 | 0.520 [0.372, 0.667] | 0.600 |
| replay | 52 | 0.385 [0.260, 0.512] | 0.481 |
| stealthy_meal | 13 | 0.077 [0.000, 0.333] | 0.462 |

### stage1_alone@0.2

| type | true alarms | start within 15 min after end [95% CI] | start after end (any, up to 30 min) |
|---|---|---|---|
| ALL | 200 | 0.165 [0.118, 0.219] | 0.215 |
| bias | 9 | 0.333 [0.000, 0.600] | 0.333 |
| delay | 13 | 0.154 [0.000, 0.400] | 0.231 |
| drift | 2 | 0.000 [0.000, 0.000] | 0.000 |
| frozen | 59 | 0.017 [0.000, 0.050] | 0.017 |
| hypo_masking_naive | 17 | 0.000 [0.000, 0.000] | 0.059 |
| noise_spike | 31 | 0.032 [0.000, 0.097] | 0.065 |
| pisa | 8 | 0.000 [0.000, 0.000] | 0.125 |
| ramp | 29 | 0.448 [0.240, 0.700] | 0.483 |
| replay | 31 | 0.419 [0.258, 0.586] | 0.548 |
| stealthy_meal | 1 | 0.000 [0.000, 0.000] | 1.000 |

## 4. What the grace period does to false alarms (variant FA0, not requested but needed to read section 3)

Alarms in the 30 minutes after an event end count as true alarms (not false alarms). Re-scoring with the attribution window ending at the event end (same alarms, same thresholds, no rethresholding) turns them into false alarms:

| stream | alarm episodes | false alarms per patient-day, current [95% CI] | without grace [95% CI] | change [95% CI] | episodes reclassified |
|---|---|---|---|---|---|
| cascade@0.2 | 440 | 0.165 [0.120, 0.215] | 0.305 [0.255, 0.362] | +0.140 [+0.113, +0.167] | 108 |
| stage1_alone@0.2 | 309 | 0.141 [0.107, 0.181] | 0.197 [0.163, 0.234] | +0.056 [+0.042, +0.070] | 43 |
| cascade@0.1 | 317 | 0.073 [0.045, 0.109] | 0.189 [0.152, 0.234] | +0.117 [+0.093, +0.142] | 90 |
| stage1_alone@0.1 | 197 | 0.064 [0.044, 0.086] | 0.088 [0.067, 0.112] | +0.025 [+0.016, +0.035] | 19 |

Recall at a matched false-alarm rate under this scoring was NOT computed: it needs new thresholds, which would change the locked design.

## 5. Limits

DEV1 only (56 persons with events, 446 non-drift events; small per-type counts, so per-type CIs are wide). Test tables were not rerun. The effect on locked test tables is not measured here.

## 6. Variants run (all logged in `results/variant_log_all.csv`)

Streams: cascade@0.2, cascade@0.1, stage 1 alone@0.2, stage 1 alone@0.1. Recall scoring: CUR, LE, LT. False-alarm scoring: current, FA0 (no grace). Nothing else was tried.
