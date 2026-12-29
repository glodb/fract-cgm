"""Device plan Step 4 comparison (main venv, NO board needed): golden_board_A.csv / golden_board_B.csv (rebuilt from the raw RX logs by
`scripts/device_replay.py --check X --from-log`) against the PC references. Writes results/device/equivalence.md.
Separates (1) input mismatches (C features) from (2) output mismatches with identical inputs (interpreter/kernel)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
D = "results/device"; G = np.load("data/interim/golden/golden_py.npz"); I = np.load("data/interim/golden/golden_int8.npz"); ns = int(G["n_series"]); q_thr = int(I["q_thr"])
meta = json.load(open(f"{D}/e20_export.json")); so, zo = meta["output_scale"], meta["output_zero_point"]
cat = lambda f: np.concatenate([f(k) for k in range(ns)])
qin_pc = np.concatenate([I[f"s{k}_qin"] for k in range(ns)]); qout_pc = cat(lambda k: I[f"s{k}_qout"]).astype(int); Xp = np.concatenate([G[f"s{k}_X"] for k in range(ns)])
to_pc = cat(lambda k: G[f"s{k}_to"]); sid = cat(lambda k: np.full(len(G[f"s{k}_t"]), k)); rid = cat(lambda k: np.arange(len(G[f"s{k}_t"]))); valid = ~np.isnan(cat(lambda k: G[f"s{k}_g"])); n = len(sid)
pf = cat(lambda k: G[f"s{k}_p"]); thr_f = meta["thr_float"]
def load(c):
    d = pd.read_csv(f"{D}/golden_board_{c}.csv"); key = d.golden_id.values * 100000 + d.row.values; ref = sid * 100000 + rid
    d = d.set_index(key).reindex(ref); assert d.q_out.notna().all(), f"check {c}: missing rows {int(d.q_out.isna().sum())}"; return d
A, B = load("A"), load("B"); L = ["# Board vs PC int8: equivalence on the golden set", "", f"Golden set: {ns} series, {n} rows ({int(valid.sum())} with a reading). PC reference = TFLite int8 interpreter (`golden_pc.csv`). int8 decision threshold: output >= {q_thr} (logit {meta['thr_logit']:.4f}).",
     f"Raw serial logs: `results/device/serial_raw_A_rx.log`, `serial_raw_B_rx.log` (the CSVs are rebuilt from them with `scripts/device_replay.py --check X --from-log`).", ""]
def outcmp(name, qb, qp, mask):
    d = qb[mask] - qp[mask]; return f"| {name} | {int(mask.sum())} | {100 * np.mean(d == 0):.4f}% | {np.abs(d).max()} | {np.abs(d).mean():.5f} | {np.abs(d).max() * so:.4f} | {int(((qb[mask] >= q_thr) != (qp[mask] >= q_thr)).sum())} |"
hdr = ["| comparison | rows | bit-exact int8 output | max |diff| (int8 steps) | mean |diff| (steps) | max |diff| in logit | decision flips |", "|---|---|---|---|---|---|---|"]
qa, qb = A.q_out.values.astype(int), B.q_out.values.astype(int); allm = np.ones(n, bool)
Qb = B[[f"q{i}" for i in range(27)]].values.astype(np.int8); rows_in_eq = (Qb == qin_pc).all(1)
L += ["## Check A (model only): board runs the PC int8 input tensors", ""] + hdr + [outcmp("A: all rows", qa, qout_pc, allm), outcmp("A: rows with a reading", qa, qout_pc, valid), ""]
L += ["## Check B (end to end): board runs C features + forecaster + rules + model on the raw readings", "",
      f"- int8 input tensors identical to the PC input tensors: {int(rows_in_eq.sum())} of {n} rows ({100 * rows_in_eq.mean():.4f}%); individual elements differing: {int((Qb != qin_pc).sum())} of {Qb.size}.",
      f"- dropout-timeout flags identical: {int((B.timeout_alarm.values == to_pc).sum())} of {n}.",
      f"- rule flags (range, rate, frozen, pisa) identical to the Python rules: {int(((B.rule_flags.values) == (Xp[:, :4] > 0.5).astype(int) @ np.array([1, 2, 4, 8])).sum())} of {n}.", ""] + hdr
L += [outcmp("B: all rows", qb, qout_pc, allm), outcmp("B: rows with a reading", qb, qout_pc, valid), outcmp("B: rows whose INPUT matched the PC (interpreter / kernel only)", qb, qout_pc, rows_in_eq), outcmp("B: rows whose input DIFFERED (feature code)", qb, qout_pc, ~rows_in_eq) if (~rows_in_eq).any() else "| B: rows whose input differed | 0 | - | - | - | - | - |", ""]
mm_out_same_in = np.flatnonzero(rows_in_eq & (qb != qout_pc)); L.append(f"Rows with identical input but different output (would point to the interpreter/kernel): {len(mm_out_same_in)}")
for r in mm_out_same_in[:30]: L.append(f"- series {sid[r]} row {rid[r]}: board {qb[r]}, PC {qout_pc[r]}")
bad_in = np.flatnonzero(~rows_in_eq); L += ["", f"Rows with a different input tensor: {len(bad_in)}"]
for r in bad_in[:30]: L.append(f"- series {sid[r]} row {rid[r]}: elements " + ", ".join(f"{j} ({int(Qb[r, j]) - int(qin_pc[r, j]):+d})" for j in np.flatnonzero(Qb[r] != qin_pc[r])))
dflip = np.flatnonzero(valid & ((qb >= q_thr) != (qout_pc >= q_thr))); L += ["", f"Decision flips (board B vs PC int8, rows with a reading): {len(dflip)}"]
for r in dflip[:30]: L.append(f"- series {sid[r]} row {rid[r]}: board output {qb[r]}, PC {qout_pc[r]} (threshold {q_thr})")
# recall and false alarms per patient-day with the SAME evaluation code
try:
    from src import evalset as ES, evaluate as E, protocol as PR
    gs = pd.read_csv(f"{D}/golden_set.csv"); a = pd.read_parquet("data/splits/assignments.parquet")
    test = ES.load_series(ES.pick_persons(a, PR.SPLIT, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, PR.SPLIT, "test", PR.MAX_DAYS); outs, evs = ES.inject_all(test, 1)
    sel = [outs[i] for i in gs.test_series_index]; sev = [evs[i] for i in gs.test_series_index]
    def alarms(dec): return [dec[sid == k] & valid[sid == k] for k in range(ns)]
    res = {"PC float": alarms(pf >= thr_f), "PC int8": alarms(qout_pc >= q_thr), "board (B, end to end)": alarms(qb >= q_thr), "board (A, PC inputs)": alarms(qa >= q_thr)}
    L += ["", "## Detection on the golden set (same evaluation code as the main results: `src/evaluate.py`, 60-minute detection window)", "", "Golden set is small (5 series, one injection seed): read as a consistency check between the four score sources, not as a performance figure.", "", "| scores from | alarms | event recall | false alarms per patient-day | events |", "|---|---|---|---|---|"]
    for nm, al in res.items():
        r = E.summarise(sel, sev, al)["flat"]; rec = r.get("recall_60", r.get("event_recall", r.get("recall", float("nan")))); L.append(f"| {nm} | {int(sum(x.sum() for x in al))} | {rec:.3f} | {r['false_alarms_per_day']:.3f} | {r.get('n_events', '')} |")
except Exception as ex:
    L += ["", f"(detection comparison not produced: {type(ex).__name__}: {ex})"]
L += ["", "## Kernel diagnostic", "", "The one-step output differences are a kernel-rounding difference, not a feature or ESP-NN effect: see `results/device/kernel_diagnostic.md` (board output is identical with ESP-NN on and off, 83 rows from the PC TFLite reference kernels and 319 from the XNNPACK delegate used for `golden_pc.csv`; no decision flips in any pair)."]
open(f"{D}/equivalence.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
