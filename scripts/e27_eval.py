"""E27 step 2: train the stage-2 false-alarm FILTER on screener-flagged training rows, then evaluate the cascade (screener flags AND filter passes) on VALIDATION persons
(seed 200) over a sweep of the filter threshold. Test persons are never loaded. Every variant is appended to results/e27_variant_log.csv.
Filter = XGBoost (max_depth 4 and window 720 min from results/stage2_best.json, other settings as in scripts/stage2_fair.py: 500 trees, lr 0.1, subsample 0.8, colsample 0.8, seed 0).
Features: stage-1 inputs + stage-1 score + 12-h window features + patient-relative features (full) or without the patient-relative ones (no_rel).
The CLOCK (hour_sin, hour_cos) is NOT given to the filter: results/timestamp_leak_check.txt shows injected onsets are not uniform in time of day.
Counts per (model, rate, threshold index, patient, type) go to results/e27_counts.csv.gz (per-patient file, not for publication)."""
import sys, json, time, os
sys.path.insert(0, ".")
TAG = os.environ.get("E27_TAG", "noclock")
import numpy as np, pandas as pd, xgboost as xgb
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, evaluate as E
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
sc = json.load(open(f"results/e27_{TAG}_screeners.json")); best = json.load(open("results/stage2_best.json"))
tp = [np.load(f"data/interim/e27_{TAG}/train_pool_seed{s}.npz") for s in PR.NN_TRAIN_INJ_SEEDS]; cols = list(tp[0]["cols"])
XT = np.concatenate([t["X"] for t in tp]); YT = np.concatenate([t["y"] for t in tp]); PT = np.concatenate([t["p"] for t in tp]); RT = np.concatenate([t["rule"] for t in tp])
vp = np.load(f"data/interim/e27_{TAG}/val_pool.npz"); XV, SV, RV, PV, RLV = vp["X"], vp["ser"], vp["row"], vp["p"], vp["rule"]
va = np.load(f"data/interim/e27_{TAG}/val_all.npz")
REL = ["rel_g", "rel_mean60", "rel_min60", "rel_max60", "med24", "iqr24"]; CLOCK = ["hour_sin", "hour_cos"]
FEATS = {"full": [c for c in cols if c not in CLOCK], "no_rel": [c for c in cols if c not in CLOCK + REL]}
ci_ = {v: [cols.index(c) for c in cs] for v, cs in FEATS.items()}
val = ES.load_series(ES.pick_persons(pd.read_parquet("data/splits/assignments.parquet"), PR.SPLIT, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), pd.read_parquet("data/splits/assignments.parquet"), PR.SPLIT, "val", PR.MAX_DAYS)
VO, VE = ES.inject_all(val, PR.NN_VAL_INJ_SEED); STEP = np.array([int(s.sampling_min.iloc[0]) for s in VO]); PID = [str(s.patient_id.iloc[0]) for s in VO]
def passes(thr, p, rule): return rule if thr is None else (p >= thr)
TASKS = []; META = []
for sname, sv in sc.items():
    thr = sv["thr"]; mt = passes(thr, PT, RT); mv = passes(thr, PV, RLV)
    for var in ("full", "no_rel"):
        m = xgb.XGBClassifier(n_estimators=500, max_depth=best["xgb_5"]["depth"], learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss", verbosity=0)
        m.fit(XT[mt][:, ci_[var]], YT[mt]); s = m.predict_proba(XV[mv][:, ci_[var]])[:, 1]
        qs = np.r_[-1.0, np.quantile(s, 1 - np.logspace(0, -2, 24)[1:])]                         # keep ALL passing rows first, then keep fractions down to 1%
        log(f"trained filter {sname}/{var}: train rows {mt.sum()} (pos {YT[mt].mean():.3f}), val flagged rows {mv.sum()}")
        for g, t in enumerate(qs): TASKS.append((f"cascade__{sname}__{var}", g, SV[mv][s >= t], RV[mv][s >= t]))
        META.append(dict(model=f"cascade__{sname}__{var}", screener=sname, variant=var, n_train_rows=int(mt.sum()), n_val_flagged=int(mv.sum())))
valid = va["valid"]; off = va["off"]; P = va["p"]; K = va["kal"]
def grid(v, n=30): return np.quantile(v[valid & ~np.isnan(v)], 1 - np.logspace(np.log10(0.2), np.log10(0.0003), n))
for name, v in (("stage1_alone", P), ("kalman_chi2", K)):
    for g, t in enumerate(grid(v)):
        hit = np.flatnonzero(valid & (v >= t)); ser = np.searchsorted(off, hit, side="right") - 1; TASKS.append((name, g, ser, hit - off[ser]))
from src import baselines as BL
for g, h in enumerate([1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40]):
    hh, ss = [], []
    for i in range(len(VO)):
        zi = va["z"][off[i]:off[i + 1]]; r_ = np.flatnonzero(BL.cusum(zi, 0.5, h)); hh.append(r_); ss.append(np.full(len(r_), i))
    TASKS.append(("cusum", g, np.concatenate(ss).astype(int), np.concatenate(hh).astype(int)))
hit = np.flatnonzero(valid & va["rule"]); ser = np.searchsorted(off, hit, side="right") - 1; TASKS.append(("rules_only", 0, ser, hit - off[ser]))
log("tasks", len(TASKS))
def work(task):
    name, g, ser, row = task; rows = []
    for i, (s, e) in enumerate(zip(VO, VE)):
        al = np.zeros(len(s), bool); al[row[ser == i]] = True; r = E.evaluate_series(s, e, al); base = dict(model=name, rate=int(STEP[i]), g=g, pid=PID[i])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"], n_alarm_rows=int(al.sum())))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0, n_alarm_rows=0))
    return rows
with Pool(8) as pool: out = pool.map(work, TASKS, chunksize=1)
C = pd.DataFrame([r for o in out for r in o]); C.to_csv(f"results/e27_{TAG}_counts.csv.gz", index=False); pd.DataFrame(META).to_csv(f"results/e27_{TAG}_filters.csv", index=False); log("wrote results/e27_counts.csv.gz", len(C))
