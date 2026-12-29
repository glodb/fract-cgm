"""E27 step 1: screeners and filter-training tables. VALIDATION ONLY: test persons are never loaded.
(a) rules-only screener, (b) stage 1 with the threshold lowered: thresholds picked on TRAINING persons (inj seeds 100/101) so that event recall ~ 0.50/0.55/0.60.
For train (seeds 100,101) and validation (seed 200) the rows flagged by the loosest screener (rules OR p >= lowest threshold) form a pool with features:
stage-1 inputs (29 raw) + stage-1 score + 12-h window features (src/stage2.features) + patient-relative features (past-only 24 h median / IQR).
Labels: 1 if the row lies inside the attribution window of a real non-drift event, else 0; rows inside drift attribution windows are dropped (drift excluded, as in stage 1/2).
Outputs data/interim/e27/{train,val}_pool.npz, val_all.npz (p and Kalman-chi2 score of every valid validation row), results/e27_screeners.{json,csv}."""
import sys, json, time, os
sys.path.insert(0, ".")
import os; os.environ.setdefault("STAGE1_CLOCK", "on")      # these exploratory scripts index the 29-column layout (clock columns present)
TAG = os.environ.get("E27_TAG", "noclock")       # stage-1 variant from scripts/timefix_stage1.py (new injections, uniform onsets)
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
from scipy.stats import chi2
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, stage2 as S2
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
WIN_MIN = 720; RULES = ["r_frozen", "r_range", "r_rate", "r_pisa"]
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]
nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
MC = json.load(open(f"results/timefix/stage1_{TAG}.json")); mu, sd = np.array(MC["mu"]), np.array(MC["sd"]); ALLC = MC["all_cols"]; IDX = [ALLC.index(c) for c in MC["cols"]]
net = M.TinyMLP(len(IDX), 1); net.load_state_dict(torch.load(f"results/timefix/stage1_{TAG}.pt")["0"]); net.eval()
COLS29 = F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick): return ES.load_series(ES.pick_persons(a, SP, role, n, pick), a, SP, role, PR.MAX_DAYS)

def kal_score(z, step, window_min=60):
    w = max(1, int(round(window_min / step))); s = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)).rolling(w, min_periods=1).sum().to_numpy()
    n = pd.Series((~np.isnan(z)).astype(float)).rolling(w, min_periods=1).sum().to_numpy().astype(int); out = np.full(len(z), np.nan); ok = n > 0
    out[ok] = -chi2.logsf(s[ok], n[ok]); return np.minimum(out, 1e4)

def rel_feats(s, step):
    g = pd.Series(s.glucose_obs.to_numpy(float)); w = 1440 // step; past = g.shift(1); r = past.rolling(w, min_periods=max(4, w // 4))
    med, q1, q3 = r.median(), r.quantile(0.25), r.quantile(0.75); iqr = (q3 - q1).clip(lower=5.0); k = max(2, 60 // step)
    m = g.rolling(k, min_periods=1)
    return np.stack([((g - med) / iqr), ((m.mean() - med) / iqr), ((m.min() - med) / iqr), ((m.max() - med) / iqr), med, iqr], 1).astype(np.float32)
REL = ["rel_g", "rel_mean60", "rel_min60", "rel_max60", "med24", "iqr24"]

def per_series(outs, evs):
    feats = F.build_features(outs, kf, lim); fcs = Fc.features(outs, nets); res = []
    for s, f, c, ev in zip(outs, feats, fcs, evs):
        step = int(s.sampling_min.iloc[0]); fr = pd.concat([f, c], axis=1); X = fr[COLS29].to_numpy(np.float64)
        Xs = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -6, 6).astype(np.float32)[:, IDX]
        with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(Xs)).squeeze(1)).numpy()
        valid = ~np.isnan(s.glucose_obs.to_numpy(float)); ts = s.timestamp.to_numpy(); pos = np.zeros(len(s), bool); drift = np.zeros(len(s), bool)
        for e in ev.itertuples():
            a0, a1 = E.attribution_window(e); m = (ts >= a0) & (ts <= a1)
            if e.type == "drift": drift |= m
            else: pos |= m
        res.append(dict(step=step, X=X.astype(np.float32), p=p, rule=fr[RULES].to_numpy().max(1) > 0, valid=valid, pos=pos, drift=drift, kal=kal_score(f.k_z.to_numpy(float), step), z=f.k_z.to_numpy(float), rel=rel_feats(s, step)))
    return res

def pool_table(outs, R, rowsel):
    """feature matrix for the rows in rowsel[i] (index arrays per series)"""
    X, ser, row, step = [], [], [], []
    for i, (s, r) in enumerate(zip(outs, R)):
        idx = rowsel[i]
        if len(idx) == 0: continue
        st = r["step"]; W, _, _ = S2.series_windows(s, st, WIN_MIN); wf = S2.features(W[idx], st)
        X.append(np.concatenate([r["X"][idx], r["p"][idx, None], wf, r["rel"][idx], np.full((len(idx), 1), st / 15.0, np.float32)], 1)); ser.append(np.full(len(idx), i)); row.append(idx)
    return np.concatenate(X), np.concatenate(ser), np.concatenate(row)
WCOLS = [f"w{i}" for i in range(S2.features(np.zeros((2, S2.n_win(5, WIN_MIN)), np.float32) + 100, 5).shape[1])]
COLNAMES = COLS29 + ["p_stage1"] + WCOLS + REL + ["step_norm"]

os.makedirs(f"data/interim/e27_{TAG}", exist_ok=True)
# ------------------------------------------------------------------ train: screeners
train = load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED); val = load("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED)
log("series train", len(train), "val", len(val))
TR = {}; 
for sd_ in PR.NN_TRAIN_INJ_SEEDS:
    outs, evs = ES.inject_all(train, sd_); TR[sd_] = (outs, evs, per_series(outs, evs)); log("train seed", sd_, "featurised")
pall = np.concatenate([r["p"][r["valid"]] for sd_ in TR for r in TR[sd_][2]])
GRID = np.quantile(pall, 1 - np.logspace(np.log10(0.30), np.log10(0.002), 30))
def train_eval(thr):
    outs_all, evs_all, al = [], [], []
    for sd_ in TR:
        o, e, R = TR[sd_]; outs_all += o; evs_all += e; al += [(r["p"] >= thr) & r["valid"] if thr is not None else r["rule"] & r["valid"] for r in R]
    r = E.summarise(outs_all, evs_all, al)["flat"]; return dict(thr=thr, recall=r["event_recall"], recall_ex_drift=r["event_recall_ex_drift"], fa_per_day=r["false_alarms_per_day"])
with Pool(8) as pool: rs = pool.map(train_eval, [None] + list(GRID))
T = pd.DataFrame(rs); T.to_csv(f"results/e27_{TAG}_screener_train_grid.csv", index=False); print(T.round(4).to_string(), flush=True)
sc = {"rules": dict(thr=None, train_recall=float(T.recall[0]), train_fa=float(T.fa_per_day[0]))}
for tgt in (0.50, 0.55, 0.60):
    j = int((T.iloc[1:].recall - tgt).abs().idxmin()); sc[f"s1_r{int(tgt*100)}"] = dict(thr=float(T.thr[j]), train_recall=float(T.recall[j]), train_fa=float(T.fa_per_day[j]), target=tgt)
json.dump(sc, open(f"results/e27_{TAG}_screeners.json", "w"), indent=1); log("screeners", json.dumps(sc))
thr_min = min(v["thr"] for v in sc.values() if v["thr"] is not None)
# ------------------------------------------------------------------ pools
def build_pool(outs, evs, R, path):
    sel = [np.flatnonzero((r["rule"] | (r["p"] >= thr_min)) & r["valid"] & ~r["drift"]) for r in R]
    X, ser, row = pool_table(outs, R, sel); y = np.concatenate([R[i]["pos"][sel[i]] for i in range(len(R)) if len(sel[i])])
    np.savez_compressed(path, X=X, y=y, ser=ser, row=row, p=X[:, 29], rule=np.concatenate([R[i]["rule"][sel[i]] for i in range(len(R)) if len(sel[i])]), cols=np.array(COLNAMES))
    log(path, X.shape, "positives", float(y.mean()))
for sd_ in PR.NN_TRAIN_INJ_SEEDS: build_pool(*TR[sd_], f"data/interim/e27_{TAG}/train_pool_seed{sd_}.npz")
del TR
vo, ve = ES.inject_all(val, PR.NN_VAL_INJ_SEED); VR = per_series(vo, ve)
# validation pool includes drift rows' labels as 'excluded' only for TRAINING; for evaluation we keep every flagged row (drift rows are real rows the cascade must judge)
sel = [np.flatnonzero((r["rule"] | (r["p"] >= thr_min)) & r["valid"]) for r in VR]; X, ser, row = pool_table(vo, VR, sel)
np.savez_compressed(f"data/interim/e27_{TAG}/val_pool.npz", X=X, ser=ser, row=row, p=X[:, 29], rule=np.concatenate([VR[i]["rule"][sel[i]] for i in range(len(VR)) if len(sel[i])]), cols=np.array(COLNAMES))
np.savez_compressed(f"data/interim/e27_{TAG}/val_all.npz", p=np.concatenate([r["p"] for r in VR]), kal=np.concatenate([r["kal"] for r in VR]), z=np.concatenate([r["z"] for r in VR]), rule=np.concatenate([r["rule"] for r in VR]),
                    valid=np.concatenate([r["valid"] for r in VR]), off=np.r_[0, np.cumsum([len(r["p"]) for r in VR])], step=np.array([r["step"] for r in VR]))
log("done val pool", X.shape)
