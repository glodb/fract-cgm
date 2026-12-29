"""Board vs PC int8 decision flips at BOTH thresholds, from the stored golden-set outputs (no new device run).
Alarm cutoff 0.304 (e20_export.json thr_float), the three stage-1-alone thresholds of Table 3 (final_thresholds.json, targets 0.1/0.2/0.5) and screener threshold THR_S (e28_screener.json). int8 decision: q_out >= logit(thr)/scale + zero_point (real-valued compare).
Writes results/device/equivalence_screener.json and .md. Uses Check B (end-to-end board run) rows that have a reading."""
import json, numpy as np, pandas as pd
D = "results/device"; ex = json.load(open(f"{D}/e20_export.json")); s, z = ex["output_scale"], ex["output_zero_point"]
pc = pd.read_csv(f"{D}/golden_pc.csv"); bd = pd.read_csv(f"{D}/golden_board_B.csv")
m = pc.merge(bd[["golden_id", "row", "q_out"]], on=["golden_id", "row"], suffixes=("_pc", "_bd")); m = m[m.valid]
out = {"rows_with_reading": int(len(m))}
FT = json.load(open("results/final_thresholds.json"))["thresholds"]["stage1_alone"]
for name, thr in (("alarm_cutoff", ex["thr_float"]), ("stage1_target_0.1", FT["0.1"]), ("stage1_target_0.2", FT["0.2"]), ("stage1_target_0.5", FT["0.5"]), ("screener_THR_S", json.load(open("results/e28_screener.json"))["THR_S"])):
    qt = float(np.log(thr / (1 - thr)) / s + z); fl = m[(m.q_out_pc >= qt) != (m.q_out_bd >= qt)]
    out[name] = {"threshold": thr, "int8_cut": qt, "flagged_pc": int((m.q_out_pc >= qt).sum()), "flagged_board": int((m.q_out_bd >= qt).sum()), "decision_flips": int(len(fl)), "flip_rows": fl[["golden_id", "row", "q_out_pc", "q_out_bd"]].to_dict("records")}
json.dump(out, open(f"{D}/equivalence_screener.json", "w"), indent=1)
L = ["# Board vs PC int8 decision flips at both thresholds", "", f"Rows with a reading: {out['rows_with_reading']} (Check B, end to end). Source: stored `golden_pc.csv` and `golden_board_B.csv`; no new device run.", "", "| threshold | value | flagged (PC) | flagged (board) | decision flips |", "|---|---|---|---|---|"]
for k in ("alarm_cutoff", "stage1_target_0.1", "stage1_target_0.2", "stage1_target_0.5", "screener_THR_S"): o = out[k]; L.append(f"| {k} | {o['threshold']:.5f} | {o['flagged_pc']} | {o['flagged_board']} | {o['decision_flips']} |")
L += ["", "Flip rows (golden_id, row, PC int8, board int8): " + "; ".join(f"{r['golden_id']},{r['row']},{r['q_out_pc']},{r['q_out_bd']}" for k in ("alarm_cutoff", "stage1_target_0.1", "stage1_target_0.2", "stage1_target_0.5", "screener_THR_S") for r in out[k]["flip_rows"])]
open(f"{D}/equivalence_screener.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
