"""Device plan Step 8 (computed offline; the BLE link itself was NOT built or measured): application-payload bytes per day, sending every reading vs sending only the windows the
on-board screener passes. Escalation share = share of scored windows whose stage-1 score >= THR_S (results/final_thresholds.json) on the 10 test injection seeds (data/interim/e20/test_seed*.npz,
float scores) and, as a consistency check, on the golden set from the BOARD's int8 outputs. The XGBoost filter and persistence rule run on the phone (decision confirmed with the user), so
the board sends every screener-passing window; the share is therefore an upper bound on windows that reach stage 2. Output: results/device/bytes_per_day.csv and bytes_per_day.md"""
import json, numpy as np, pandas as pd
thr_s = json.load(open("results/final_thresholds.json"))["THR_S"]; meta = json.load(open("results/device/e20_export.json")); so, zo = meta["output_scale"], meta["output_zero_point"]
rows = []
for sd in range(1, 11):
    z = np.load(f"data/interim/e20/test_seed{sd}.npz"); st = z["X"][:, 12]; p = z["p_float"]
    for rate, m in ((5, st < 0), (15, st > 1)): rows.append(dict(seed=sd, step=rate, rows=int(m.sum()), share=float((p[m] >= thr_s).mean())))
sh = pd.DataFrame(rows); agg = sh.groupby("step").share.agg(["mean", "min", "max"]); ns = sh.groupby("step").rows.sum()
# golden check from board int8 outputs
G = np.load("data/interim/golden/golden_py.npz"); B = pd.read_csv("results/device/golden_board_B.csv"); q_s = int(np.ceil(np.log(thr_s / (1 - thr_s)) / so + zo - 1e-9)); gs = {}
for k in range(int(G["n_series"])):
    step = int(G[f"s{k}_step"]); v = ~np.isnan(G[f"s{k}_g"]); q = B[B.golden_id == k].sort_values("row").q_out.values
    a = gs.setdefault(step, [0, 0]); a[0] += int((q[v] >= q_s).sum()); a[1] += int(v.sum())
# payload definitions (design assumptions, not measured)
HDR = 2 + 4 + 1 + 1            # window id u16, timestamp u32, int8 score, rule-flag byte
RAW = 4 + 2                    # timestamp u32 + glucose u16 per reading
WIN_MIN = 360                  # stage-2 window (src/stage2.py WINDOW_MIN), raw readings as uint16 on the regular grid, 0xFFFF = missing
out = []
for step, n in ((5, 288), (15, 96)):
    nread = WIN_MIN // step; esc_payload = HDR + 2 * nread; share = float(agg.loc[step, "mean"]); all_b = n * RAW
    for tag, s_ in (("mean over 10 test seeds", share), ("lowest seed", float(agg.loc[step, "min"])), ("highest seed", float(agg.loc[step, "max"]))):
        e = n * s_ * esc_payload; out.append(dict(sampling_min=step, windows_per_day=n, escalation_share=s_, share_basis=tag, bytes_per_day_every_reading=all_b, escalated_payload_bytes=esc_payload, bytes_per_day_escalated_only=e, ratio_escalated_over_all=e / all_b))
    g = gs[step]; s_ = g[0] / g[1]; e = n * s_ * esc_payload; out.append(dict(sampling_min=step, windows_per_day=n, escalation_share=s_, share_basis=f"golden set, board int8 output ({g[0]} of {g[1]} windows)", bytes_per_day_every_reading=all_b, escalated_payload_bytes=esc_payload, bytes_per_day_escalated_only=e, ratio_escalated_over_all=e / all_b))
d = pd.DataFrame(out); d.to_csv("results/device/bytes_per_day.csv", index=False)
L = ["# Bytes sent per day: every reading vs escalated windows only (computed, not measured)", "",
"**Computed offline from payload definitions and measured escalation shares. No BLE link was built or measured; link-layer framing (headers, MIC, fragmentation at the default ATT MTU) and radio energy are NOT included.** These are application-payload bytes.", "",
"## Payload definitions (design assumptions)", "",
f"- Sending every reading: {RAW} bytes per reading (uint32 timestamp + uint16 glucose in mg/dL).",
f"- Sending an escalated window: {HDR}-byte header (window id u16, timestamp u32, int8 score, rule-flag byte) + the raw readings of the stage-2 window ({WIN_MIN} min, `src/stage2.py` WINDOW_MIN): {WIN_MIN // 5} readings x 2 B = {2 * (WIN_MIN // 5)} B at 5-min sampling, {WIN_MIN // 15} x 2 B = {2 * (WIN_MIN // 15)} B at 15-min sampling (uint16 on the regular grid, 0xFFFF = missing); totals {HDR + 2 * (WIN_MIN // 5)} B and {HDR + 2 * (WIN_MIN // 15)} B. The full window is re-sent for every escalated window (conservative; overlapping windows are not de-duplicated).",
"- Windows per day: 288 at 5-min sampling, 96 at 15-min (every scheduled reading gives one window; days with missing readings send slightly less).", "",
"## Escalation share (screener threshold THR_S = %.6f from `results/final_thresholds.json`)" % thr_s, "",
"Share of scored windows with stage-1 score >= THR_S. The XGBoost filter and the persistence rule run on the phone, so the board sends every screener-passing window; the share reaching stage 2 is lower.", "",
"| sampling | share, mean over 10 test seeds | lowest / highest seed | scored windows over all seeds | golden set, board int8 output |", "|---|---|---|---|---|"]
for step in (5, 15): L.append(f"| {step} min | {agg.loc[step, 'mean']:.4f} | {agg.loc[step, 'min']:.4f} / {agg.loc[step, 'max']:.4f} | {int(ns.loc[step])} | {gs[step][0] / gs[step][1]:.4f} ({gs[step][0]} of {gs[step][1]}) |")
L += ["", "The test windows include the injected faults and attacks (about 30% of patient-days carry 1-3 events), so a real wearer's share would be lower.", "", "## Bytes per day", "",
"| sampling | every reading (B/day) | escalated windows only, mean share (B/day) | ratio | range over seeds (B/day) |", "|---|---|---|---|---|"]
for step in (5, 15):
    a = d[(d.sampling_min == step)]; m = a[a.share_basis.str.startswith("mean")].iloc[0]; lo = a[a.share_basis == "lowest seed"].iloc[0]; hi = a[a.share_basis == "highest seed"].iloc[0]
    L.append(f"| {step} min | {m.bytes_per_day_every_reading:.0f} | {m.bytes_per_day_escalated_only:.0f} | {m.ratio_escalated_over_all:.2f} | {lo.bytes_per_day_escalated_only:.0f} - {hi.bytes_per_day_escalated_only:.0f} |")
L += ["", "**Important reading of this result:** with a 6-hour raw window per escalated window, sending only escalated windows is NOT cheaper than sending every 6-byte reading at these escalation shares (ratio above 1 at 5-min sampling means more bytes). The saving of the cascade is in phone-side and cloud-side computation and in what leaves the phone, not in bytes over the link, unless the escalation payload is shortened (for example sending only readings the phone has not yet received). Alternative payloads were not evaluated and no numbers are given for them.",
"If the readings are streamed to the phone anyway (as in a normal CGM app), the comparison is between sending every reading to the cloud and sending only escalated windows from the phone to the cloud; the byte counts per day above apply to that link too.", "",
"## Limits", "", "Payload layouts are design choices made for this estimate; shares come from simulated injections on test persons; the BLE link, the phone app and the cloud path were not built; header sizes of the actual link are excluded."]
open("results/device/bytes_per_day.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[14:40]))
