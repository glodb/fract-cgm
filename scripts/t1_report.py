"""Write results/t1_attack_end_check.md from the T1 CSVs and append the T1 variants to results/variant_log_all.csv (run after t1_attack_end_check.py)."""
import pandas as pd, os
T = pd.read_csv("results/t1_attack_end_recall.csv"); S = pd.read_csv("results/t1_share_after_end.csv"); J = pd.read_csv("results/t1_end_jump_size.csv").set_index("type"); F = pd.read_csv("results/t1_fa_without_grace.csv")
# (type, inject.py lines, how it ends)
END = [("pisa", "130-144 (curve 139)", "GRADUAL: filter decay over 5 tau after the pulse, offset about 0.7% of peak at the last row"),
       ("frozen", "160-167 (165)", "SUDDEN: held value reverts to the true value at the next row"),
       ("dropout", "170-177 (175)", "SUDDEN resumption: NaN run, readings come back at the true value (no offset to jump)"),
       ("noise_spike", "180-196 (189, 193)", "NO PERSISTENT OFFSET: zero-mean noise or isolated spikes simply stop"),
       ("drift", "199-218 (215)", "SUDDEN: offset grows linearly to 5-20% over 2-5 days, then drops to 0 (end never scored: only first 60 min count)"),
       ("bias", "222-231 (228)", "SUDDEN: constant offset of 10/20/40 mg/dL removed at once"),
       ("ramp", "233-242 (239)", "SUDDEN: offset has grown by 0.1-1 mg/dL/min for 60-360 min, then drops to 0 (largest jump)"),
       ("replay", "244-257 (253)", "SUDDEN: replayed old segment switches back to the live trace"),
       ("delay", "259-268 (265)", "SUDDEN, size = glucose change over the 15-45 min shift"),
       ("stealthy_meal", "282-297 (291)", "SUDDEN: constant 10-25 mg/dL offset removed at once"),
       ("hypo_masking_naive", "299-319 (317)", "CONTINUOUS: max(true, floor) equals the true value at the edges (plateau version)"),
       ("hypo_masking", "322-343 (340-341)", "RAMPED over the 15-min margin, small residual step on the last row (shape-preserving version)")]
L = ["# T1 attack-ending check (DEV1 only; no test persons, no training, no model change)", "",
     "Script: `scripts/t1_attack_end_check.py` (reuses the E28 pipeline code unchanged), report `scripts/t1_report.py`. Data: DEV1 = validation-role persons group 1, injection seed 300 (the E28 design set); DEV2 not used (confirmation was run once). Locked stage 1 (clock-free retrain), locked filter design V2p with persistence, locked E28 thresholds from `results/e28_locked.json`; device timeout off. Sanity check: the per-event counts reproduce the logged E28 DEV1 counts exactly (466 events; detected 151 / 112 / 125 / 94 for cascade@0.2, stage 1@0.2, cascade@0.1, stage 1@0.1; `results/logs/t1_run.log`).", "",
     "## 1. How each event ends in `src/inject.py`", "", "Last column: median absolute offset (observed minus true, mg/dL) on the last event row and on the next row, measured on the DEV1 events (`results/t1_end_jump_size.csv`).", "",
     "| type | lines | ending | median offset, last row | next row | events |", "|---|---|---|---|---|---|"]
for t, ln, d in END:
    j = J.loc[t] if t in J.index else None
    L.append(f"| {t} | {ln} | {d} | {j.median_abs_offset_last_reading:.1f} | {j.median_abs_offset_next_reading:.1f} | {int(j.n)} |" if j is not None else f"| {t} | {ln} | {d} | - | - | 0 |")
L += ["", "Eight of the twelve types end with a sudden return to the true value (frozen, dropout, drift, bias, ramp, replay, delay, stealthy meal); noise has no offset to remove. Pisa, plateau hypo masking and shape-preserving hypo masking return gradually or continuously.", "",
      "## 2. Recall per type, as counted now and counting only alarms before the event ends", "",
      "CUR = alarm in [start, min(end+30 min, start+60)] (`src/evaluate.py:101-104`). LE = alarm in [start, min(end, start+60)]. LT = strictly before the last manipulated row (sensitivity). Differences are LE/LT minus CUR, 95% patient-level bootstrap CI (2000 draws, seed 0); an alarm window can only shrink, so the difference is never positive. 'Only after end' = events that CUR counts as caught and LE does not.", ""]
for s in ["cascade@0.2", "stage1_alone@0.2", "cascade@0.1", "stage1_alone@0.1"]:
    L += [f"### {s}", "", "| type | events | CUR recall [95% CI] | LE recall | LE - CUR [95% CI] | LT - CUR [95% CI] | events caught only after end |", "|---|---|---|---|---|---|---|"]
    for r in T[T.stream == s].itertuples():
        L.append(f"| {r.type} | {r.n_events} | {r.recall_current:.3f} [{r.cur_lo:.3f}, {r.cur_hi:.3f}] | {r.recall_before_end:.3f} | {r.diff_before_end:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | {r.diff_strict:+.3f} [{r.diff_strict_lo:+.3f}, {r.diff_strict_hi:+.3f}] | {r.events_caught_only_after_end} |")
    L.append("")
big = T[(T.diff_before_end <= -0.05) | (T.diff_strict <= -0.05)]
L += ["### Types that drop by 0.05 or more", ""] + ([f"- {r.stream}, {r.type}: LE - CUR {r.diff_before_end:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}], LT - CUR {r.diff_strict:+.3f} (CUR {r.recall_current:.3f}, LE {r.recall_before_end:.3f}; {r.events_caught_only_after_end} of {r.n_events} events)" for r in big.itertuples()] or ["none"]) + [""]
L += ["## 3. Share of true alarms that start within 15 minutes after the event ends", "", "A true alarm = alarm episode overlapping an event's attribution window (`src/evaluate.py:106-110`). 'Within 15 min' = first reading of the episode is after the event end and at most 15 min later; 'after end (any)' includes the full 30-min grace. CI: patient-level bootstrap.", ""]
for s in ["cascade@0.2", "stage1_alone@0.2"]:
    L += [f"### {s}", "", "| type | true alarms | start within 15 min after end [95% CI] | start after end (any, up to 30 min) |", "|---|---|---|---|"]
    for r in S[S.stream == s].itertuples(): L.append(f"| {r.type} | {r.true_episodes} | {r.share_start_within_15min_after_end:.3f} [{r.lo:.3f}, {r.hi:.3f}] | {r.share_start_after_end_any:.3f} |")
    L.append("")
L += ["## 4. What the grace period does to false alarms (variant FA0, not requested but needed to read section 3)", "",
      "Alarms in the 30 minutes after an event end count as true alarms (not false alarms). Re-scoring with the attribution window ending at the event end (same alarms, same thresholds, no rethresholding) turns them into false alarms:", "",
      "| stream | alarm episodes | false alarms per patient-day, current [95% CI] | without grace [95% CI] | change [95% CI] | episodes reclassified |", "|---|---|---|---|---|---|"]
for r in F.itertuples(): L.append(f"| {r.stream} | {r.episodes} | {r.fa_per_day_current:.3f} [{r.cur_lo:.3f}, {r.cur_hi:.3f}] | {r.fa_per_day_no_grace:.3f} [{r.ng_lo:.3f}, {r.ng_hi:.3f}] | {r.diff:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | {r.episodes_reclassified} |")
L += ["", "Recall at a matched false-alarm rate under this scoring was NOT computed: it needs new thresholds, which would change the locked design.", "",
      "## 5. Limits", "", "DEV1 only (56 persons with events, 446 non-drift events; small per-type counts, so per-type CIs are wide). Test tables were not rerun. The effect on locked test tables is not measured here.", "",
      "## 6. Variants run (all logged in `results/variant_log_all.csv`)", "", "Streams: cascade@0.2, cascade@0.1, stage 1 alone@0.2, stage 1 alone@0.1. Recall scoring: CUR, LE, LT. False-alarm scoring: current, FA0 (no grace). Nothing else was tried."]
open("results/t1_attack_end_check.md", "w").write("\n".join(L) + "\n")
rows = []
for s in ["cascade@0.2", "cascade@0.1", "stage1_alone@0.2", "stage1_alone@0.1"]:
    a = T[(T.stream == s) & (T.type == "ALL (no drift)")].iloc[0]
    for lab, v in (("CUR", a.recall_current), ("LE", a.recall_before_end), ("LT", a.recall_strictly_before_end)):
        rows.append(dict(experiment="T1", variant=f"{s} recall scoring {lab} (all types except drift, thresholds locked, no tuning)", eval_set="DEV1 (val-role group 1, inj seed 300)", date="2026-12-22", recall_at_fa_0_2=v if s.endswith("@0.2") else "", recall_at_fa_0_1=v if s.endswith("@0.1") else ""))
for r in F.itertuples(): rows.append(dict(experiment="T1", variant=f"{r.stream} false alarms per day: current {r.fa_per_day_current:.3f}, no grace {r.fa_per_day_no_grace:.3f}", eval_set="DEV1 (val-role group 1, inj seed 300)", date="2026-12-22", recall_at_fa_0_2="", recall_at_fa_0_1=""))
pd.DataFrame(rows).to_csv("results/variant_log_all.csv", mode="a", header=False, index=False)
print(len(rows), "variant rows appended"); print("\n".join(L[:30]))
