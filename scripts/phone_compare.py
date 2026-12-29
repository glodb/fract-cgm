"""Phone stage: compare the phone program's output with the PC reference (results/phone/pc_reference.csv, pc_features_s*.npz).
  python scripts/phone_compare.py <run_dir> <tag>     run_dir holds out_s{k}.csv and feat_s{k}.bin written by phone_filter (any CPU)
Writes <run_dir>/compare_<tag>.json and .md. Reads only files in results/phone/ and the run directory. Nothing is tuned."""
import sys, json, glob, numpy as np, pandas as pd
D, tag = sys.argv[1], sys.argv[2]; P = "results/phone/"; OPS = [0.1, 0.2, 0.3, 0.5]
ref = pd.read_csv(P + "pc_reference.csv"); out = []; mem = {}; fd = []
for k in range(5):
    o = pd.read_csv(f"{D}/out_s{k}.csv", comment="#"); r = ref[ref.golden_id == k].reset_index(drop=True); assert len(o) == len(r)
    for l in open(f"{D}/out_s{k}.csv"):
        if l.startswith("# Vm"): mem.setdefault(l.split(":")[0].strip("# "), []).append(int(l.split()[-2]))
    o["golden_id"] = k; o["row"] = np.arange(len(o)); o = o.merge(r, on=["golden_id", "row"], suffixes=("", "_pc")); out.append(o)
    raw = np.fromfile(f"{D}/feat_s{k}.bin", np.uint8); rec = 4 + 95 * 4; n = len(raw) // rec; seqs = np.frombuffer(raw.reshape(n, rec)[:, :4].tobytes(), np.int32); X = np.frombuffer(raw.reshape(n, rec)[:, 4:].tobytes(), np.float32).reshape(n, 95)
    z = np.load(P + f"pc_features_s{k}.npz"); both = np.intersect1d(seqs, z["row"]); a = X[np.searchsorted(seqs, both)]; b = z["X"][np.searchsorted(z["row"], both)]
    fd.append(pd.DataFrame(dict(k=k, n=len(both), maxabs=np.nanmax(np.abs(a - b), 0), maxrel=np.nanmax(np.abs(a - b) / (np.abs(b) + 1e-6), 0), nan_mismatch=(np.isnan(a) != np.isnan(b)).sum(0), feat=np.arange(95))))
A = pd.concat(out, ignore_index=True); res = dict(tag=tag, rows=len(A), rows_with_reading=int(A.valid.sum()))
res["stage1_p_max_abs_diff_vs_pc"] = float(np.nanmax(np.abs(A.p - A.p_pc))); res["board_flag_rows"] = int(A.flag.sum()); res["pc_screened_rows"] = int(A.pc_screened.sum())
res["gate_mismatch_rows"] = int((A.flag.astype(bool) != A.pc_screened).sum()); res["gate_board_only"] = int((A.flag.astype(bool) & ~A.pc_screened).sum()); res["gate_pc_only"] = int((~A.flag.astype(bool) & A.pc_screened).sum())
both = A[A.flag.astype(bool) & A.pc_screened]; res["filter_rows_both"] = len(both); res["filter_score_max_abs_diff"] = float(np.abs(both.f - both.f_pc).max()); res["filter_score_identical_rows"] = int((both.f == both.f_pc).sum())
res["operating_points"] = {}
for op, t in zip(OPS, [0.6139080230134436, 0.4128499321290576, 0.3514624125408593, 0.24611495964878177]):
    ph, pc = A[f"alarm{OPS.index(op)}"].astype(bool), A[f"pc_alarm_{op}"].astype(bool); dif = ph != pc
    # cause: a decision is gate-caused if the board flag differs from the PC screener on this row or the previous row of the same series
    prev_gate = A.groupby("golden_id").apply(lambda g: (g.flag.astype(bool) != g.pc_screened).shift(1, fill_value=False)).reset_index(level=0, drop=True)
    gate = ((A.flag.astype(bool) != A.pc_screened) | prev_gate).to_numpy()
    res["operating_points"][str(op)] = dict(threshold=t, pc_alarms=int(pc.sum()), phone_alarms=int(ph.sum()), rows_different=int(dif.sum()), different_with_gate_difference=int((dif & gate).sum()), different_without_gate_difference=int((dif & ~gate).sum()), phone_only=int((ph & ~pc).sum()), pc_only=int((~ph & pc).sum()))
def st(x): return dict(n=int(len(x)), median_us=float(np.median(x)), p95_us=float(np.percentile(x, 95)), max_us=float(np.max(x)), mean_us=float(np.mean(x)))
res["time_per_reading_all_us"] = st(A.us_total); res["time_flagged_total_us"] = st(A[A.flag == 1].us_total); res["time_stage1_all_us"] = st(A.us_stage1); res["time_filter_flagged_us"] = st(A[A.flag == 1].us_filter)
res["time_by_step_flagged_us"] = {str(s): st(A[(A.flag == 1) & (A.step == s)].us_total) for s in (5, 15)}
res["memory_kB"] = {k: v for k, v in mem.items()}
F = pd.concat(fd); res["feature_diff_max_abs_by_feature_top5"] = F.groupby("feat").maxabs.max().sort_values(ascending=False).head(5).round(6).to_dict(); res["feature_nan_mismatches"] = int(F.nan_mismatch.sum())
json.dump(res, open(f"{D}/compare_{tag}.json", "w"), indent=1); A.to_csv(f"{D}/decisions_{tag}.csv", index=False); print(json.dumps(res, indent=1))
