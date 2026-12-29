"""E20 step 3 (main venv): float vs int8 stage-1 classifier on validation and test persons: ECE (15 bins), Brier, AUROC, decision flips,
and the paper metrics (recall in the 60-min detection window, false alarms per patient-day) with the SAME evaluation code (src/evaluate.py).
Device decision = int8 output >= q_thr, where q_thr is the smallest int8 value whose dequantised logit >= logit(0.30312359) (no float sigmoid on the device).
Also reports the int8 model at its OWN validation-chosen threshold (lowest int8 level with val FA/day <= 0.5). Output results/e20_int8_audit.{csv,txt}."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR, stage1_models as M
meta = json.load(open("results/device/e20_export.json")); so, zo = meta["output_scale"], meta["output_zero_point"]
sig = lambda z: 1 / (1 + np.exp(-z)); q_thr = int(np.ceil(meta["thr_logit"] / so + zo - 1e-9))
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
def split_alarms(outs, d, mask_rows):
    """mask_rows: boolean per scored row -> list of per-series alarm arrays"""
    al = [np.zeros(len(s), bool) for s in outs]
    for k in np.flatnonzero(mask_rows): al[d["series"][k]][d["row"][k]] = True
    return al
def stats(p, y): return dict(ece=M.ece(p, y.astype(float)), brier=float(np.mean((p - y) ** 2)), auroc=M.auroc(p, y))
rows, thr_f = [], meta["thr_float"]
def load(name):
    d = np.load(f"data/interim/e20/{name}.npz"); q = np.load(f"data/interim/e20/int8_{name}.npz"); return d, q
# --- validation: own int8 threshold
d, q = load("val"); vo, vev = ES.inject_all(val, PR.NN_VAL_INJ_SEED)
for qt in range(q_thr - 25, q_thr + 26):
    r = E.summarise(vo, vev, split_alarms(vo, d, q["q_out"] >= qt))["flat"]
    if qt == q_thr: print("val int8 at converted float threshold:", {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
    if r["false_alarms_per_day"] <= PR.ALERT_TARGET_FA_PER_DAY: q_own = qt; break
else: q_own = q_thr + 25
pf, pq = d["p_float"], sig(q["logit_int8"]); y = d["y"]
rows.append(dict(split="val", model="float", **stats(pf, y))); rows.append(dict(split="val", model="int8", **stats(pq, y)))
print("q_thr (converted float threshold)", q_thr, "q_own (int8 val-chosen)", q_own)
# --- test
ag = {k: [] for k in ("float", "int8_conv", "int8_own")}; PP, PQ, YY, FL = [], [], [], []
for sd_ in PR.EVAL_SEEDS:
    d, q = load(f"test_seed{sd_}"); outs, evs = ES.inject_all(test, sd_); pf, pq = d["p_float"], sig(q["logit_int8"])
    dec = {"float": pf >= thr_f, "int8_conv": q["q_out"] >= q_thr, "int8_own": q["q_out"] >= q_own}
    for k, m in dec.items():
        for rate in (None, 5, 15):
            al = split_alarms(outs, d, m); keep = [i for i, o in enumerate(outs) if rate is None or int(o.sampling_min.iloc[0]) == rate]
            r = E.summarise([outs[i] for i in keep], [evs[i] for i in keep], [al[i] for i in keep])["flat"]
            ag[k].append(dict(seed=sd_, rate=rate or "all", recall=r["event_recall"], fa_per_day=r["false_alarms_per_day"]))
    FL.append(int((dec["float"] != dec["int8_conv"]).sum())); PP.append(pf); PQ.append(pq); YY.append(d["y"])
    print("seed", sd_, "decision flips float->int8:", FL[-1], "of", len(pf), flush=True)
PP, PQ, YY = map(np.concatenate, (PP, PQ, YY)); rows.append(dict(split="test", model="float", **stats(PP, YY))); rows.append(dict(split="test", model="int8", **stats(PQ, YY)))
pd.DataFrame(rows).to_csv("results/e20_int8_audit.csv", index=False)
T = pd.concat({k: pd.DataFrame(v) for k, v in ag.items()}, names=["model"]).reset_index(level=0).groupby(["model", "rate"])[["recall", "fa_per_day"]].mean()
T.to_csv("results/e20_int8_operating_point.csv")
print(pd.DataFrame(rows).round(4).to_string(index=False)); print(T.round(3).to_string())
print("max |p_int8 - p_float| over test rows:", float(np.abs(PP - PQ).max()), "mean:", float(np.abs(PP - PQ).mean()), "| total decision flips:", sum(FL), "of", len(PP))
