# Bytes sent per day: every reading vs escalated windows only (computed, not measured)

**Computed offline from payload definitions and measured escalation shares. No BLE link was built or measured; link-layer framing (headers, MIC, fragmentation at the default ATT MTU) and radio energy are NOT included.** These are application-payload bytes.

## Payload definitions (design assumptions)

- Sending every reading: 6 bytes per reading (uint32 timestamp + uint16 glucose in mg/dL).
- Sending an escalated window: 8-byte header (window id u16, timestamp u32, int8 score, rule-flag byte) + the raw readings of the stage-2 window (360 min, `src/stage2.py` WINDOW_MIN): 72 readings x 2 B = 144 B at 5-min sampling, 24 x 2 B = 48 B at 15-min sampling (uint16 on the regular grid, 0xFFFF = missing); totals 152 B and 56 B. The full window is re-sent for every escalated window (conservative; overlapping windows are not de-duplicated).
- Windows per day: 288 at 5-min sampling, 96 at 15-min (every scheduled reading gives one window; days with missing readings send slightly less).

## Escalation share (screener threshold THR_S = 0.084620 from `results/final_thresholds.json`)

Share of scored windows with stage-1 score >= THR_S. The XGBoost filter and the persistence rule run on the phone, so the board sends every screener-passing window; the share reaching stage 2 is lower.

| sampling | share, mean over 10 test seeds | lowest / highest seed | scored windows over all seeds | golden set, board int8 output |
|---|---|---|---|---|
| 5 min | 0.0692 | 0.0676 / 0.0712 | 2963976 | 0.0382 (296 of 7749) |
| 15 min | 0.1261 | 0.1231 / 0.1289 | 176846 | 0.0744 (142 of 1908) |

The test windows include the injected faults and attacks (about 30% of patient-days carry 1-3 events), so a real wearer's share would be lower.

## Bytes per day

| sampling | every reading (B/day) | escalated windows only, mean share (B/day) | ratio | range over seeds (B/day) |
|---|---|---|---|---|
| 5 min | 1728 | 3031 | 1.75 | 2959 - 3116 |
| 15 min | 576 | 678 | 1.18 | 662 - 693 |

**Important reading of this result:** with a 6-hour raw window per escalated window, sending only escalated windows is NOT cheaper than sending every 6-byte reading at these escalation shares (ratio above 1 at 5-min sampling means more bytes). The saving of the cascade is in phone-side and cloud-side computation and in what leaves the phone, not in bytes over the link, unless the escalation payload is shortened (for example sending only readings the phone has not yet received). Alternative payloads were not evaluated and no numbers are given for them.
If the readings are streamed to the phone anyway (as in a normal CGM app), the comparison is between sending every reading to the cloud and sending only escalated windows from the phone to the cloud; the byte counts per day above apply to that link too.

## Limits

Payload layouts are design choices made for this estimate; shares come from simulated injections on test persons; the BLE link, the phone app and the cloud path were not built; header sizes of the actual link are excluded.
