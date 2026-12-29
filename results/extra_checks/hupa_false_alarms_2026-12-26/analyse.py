# NOTE (copy in fract-cgm): this script is the original, shipped for reference. It imports e35_pipeline (simulator study code), which is NOT part of this repository, so it does not run here. It re-scored the 5-min locked test persons; its per-person outputs are not shipped. Only the summary numbers (RESULT.md, false_alarms_by_source.csv) are.
"""READ-ONLY check after the lock (2026-12-26). Re-scores the 5-min LOCKED test persons with the locked models/thresholds (no training, no tuning, nothing written outside this folder) to get the TIMES of the
cascade false alarms at target 0.2 (timeout off), seeds 1-10. Reproduction check: per person the false-alarm episode count must equal results/final_test_counts.csv.gz (n_eps - true_eps, cascade@0.2, timeout 0)."""
import sys, json, time; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np, pandas as pd, torch, xgboost as xgb
from src import evalset as ES, protocol as PR, evaluate as E, stage1_features as F
from src.cascade import Pipe, persist
import e35_pipeline as P35
OUT = "results/extra_checks/hupa_false_alarms_2026-12-26"; t0 = time.time()
Pt = P35.locked_parts(); PIPE = Pipe(Pt["cols"], Pt["MU"], Pt["SD"], Pt["net"], Pt["kf"], Pt["lim"], Pt["nets"])
fin = json.load(open("results/final_thresholds.json")); THR_S = fin["THR_S"]; THR = fin["thresholds"]["cascade"]["0.2"]
FLT = xgb.XGBClassifier(); FLT.load_model("results/timefix/e28_filter_V2.json")
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS); test = [s for s in test if int(s.sampling_min.iloc[0]) == 5]
print(len(test), "5-min test series", flush=True)
def filled_mask(g, L):
    """rows on an exactly straight line: >= L consecutive interior points with zero second difference (so >= L+2 points on one line)"""
    n = len(g); d2 = np.full(n, np.nan); d2[1:-1] = g[2:] - 2 * g[1:-1] + g[:-2]; z = np.abs(d2) < 1e-9; z[np.isnan(d2)] = False
    m = np.zeros(n, bool); i = 0
    while i < n:
        if z[i]:
            j = i
            while j + 1 < n and z[j + 1]: j += 1
            if j - i + 1 >= L: m[max(i - 1, 0):min(j + 2, n)] = True
            i = j + 1
        else: i += 1
    return m
def filled_strict(g):
    """L=2 straight runs that contain at least one non-integer value (chance of this in integer-valued data is about zero; used as the 'strict' definition)"""
    m = filled_mask(g, 2); out = np.zeros(len(g), bool); i = 0; n = len(g)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]: j += 1
            seg = g[i:j + 1]; seg = seg[~np.isnan(seg)]
            if len(seg) and (np.abs(seg - np.round(seg)) > 1e-6).any(): out[i:j + 1] = True
            i = j + 1
        else: i += 1
    return out
FIL = {L: [filled_mask(s.glucose_mgdl.to_numpy(float), L) for s in test] for L in (2, 3)}; FIL["S"] = [filled_strict(s.glucose_mgdl.to_numpy(float)) for s in test]
pids = [str(s.patient_id.iloc[0]) for s in test]; eps_rows = []; person_rows = []; inp = []
for seed in PR.EVAL_SEEDS:
    o, e = ES.inject_all(test, seed); R = PIPE.per_series(o, e)
    sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R]; X, SS, WW = PIPE.rows_matrix(o, R, sel); s = FLT.predict_proba(X)[:, 1]; pas = persist(s >= THR, SS, WW)
    for i, (ss, r, ev) in enumerate(zip(o, R, e)):
        al = np.zeros(len(ss), bool); al[WW[pas][SS[pas] == i]] = True; al = E.full_alarm(al, ss); ts = ss.timestamp.to_numpy(); step = 5
        eps = E.episodes(al, ts, step); in_win = np.zeros(len(ss), bool)
        for ev_ in ev.itertuples():
            a0, a1 = E.attribution_window(ev_); in_win |= (ts >= a0) & (ts <= a1)
        nfa = 0
        for (x0, x1) in eps:
            if in_win[x0:x1 + 1].any(): continue
            nfa += 1; rec = dict(pid=pids[i], seed=seed, start=ts[x0], end=ts[x1], n_rows=int(al[x0:x1 + 1].sum()))
            for L in (2, 3, "S"):
                f = FIL[L][i]; rec[f"on_filled_L{L}"] = bool(f[x0:x1 + 1].any())
                lo = max(0, x0 - 12); hi = min(len(ss), x1 + 13); rec[f"within60_filled_L{L}"] = bool(f[lo:hi].any())   # 12 rows of 5 min = 60 min each side
            eps_rows.append(rec)
        person_rows.append(dict(pid=pids[i], seed=seed, n_eps=len(eps), fa_eps=nfa, days=int(ss.timestamp.dt.normalize().nunique())))
        if seed == 1:
            clean = r["valid"] & ~r["pos"] & ~r["drift"]; med = np.nanmedian(r["X"][clean], axis=0) if clean.any() else np.full(len(PIPE.cols), np.nan)
            inp.append(dict(pid=pids[i], n_clean_rows=int(clean.sum()), share_p_ge_THR_S=float(((r["p"] >= THR_S) & clean).sum() / max(clean.sum(), 1)), **{c: float(v) for c, v in zip(PIPE.cols, med)}))
    print(f"[{time.time()-t0:5.0f}s] seed {seed}", flush=True)
pd.DataFrame(eps_rows).to_csv(f"{OUT}/fa_episodes.csv", index=False); pd.DataFrame(person_rows).to_csv(f"{OUT}/per_person_seed.csv", index=False); pd.DataFrame(inp).to_csv(f"{OUT}/stage1_input_medians_seed1.csv", index=False)
fm = pd.DataFrame([dict(pid=p, **{f"filled_share_L{L}": float(FIL[L][i].mean()) for L in (2, 3, "S")}, n_rows=len(test[i])) for i, p in enumerate(pids)]); fm.to_csv(f"{OUT}/filled_share_per_person.csv", index=False); print("done", time.time() - t0)
