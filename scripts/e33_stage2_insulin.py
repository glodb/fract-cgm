"""E33: does insulin help the STAGE-2 filter? (validation-role / training-role persons only; no test person.) PRE-DECLARED DECISION RULE: adopt insulin features in stage 2 only if the gain of arm A1 over arm A0 in event recall at 0.2 false alarms
per patient-day has a 95% patient-bootstrap CI entirely above zero on the fresh decision persons. A2 (insulin + carbs) is reported but cannot trigger adoption (several sources log no carbs).
Design: same cascade as E28 (clock-free stage-1 screener at the E28 threshold, XGBoost filter V2 settings, persistence), MetaboNet persons only, 5-min only, days with >= 70% usable insulin; all arms train on EXACTLY the same FILT persons (training-role group 1,
inj seeds 110/111) and are scored on the same fresh decision persons (training-role groups 4 and 5, validation-role group 3; inj seed 500; none used before). Arms: A0 no insulin; A1 + insulin features; A2 + insulin + carbs. 3 XGBoost seeds per arm.
Insulin features at stage 2 (past data only): E32 columns (iob, insulin delivered 30/60/120/360 min, expected glucose effect, missing fraction/flag) + expected effect summed over 60/180 min and the glucose change NOT explained by insulin over 60/180 min.
Outputs results/e33_counts.csv.gz (per person), results/e33_gain.csv, results/e33_decision.json."""
import sys, json, time, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, xgboost as xgb
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, insulin as I
from src.cascade import Pipe, persist
t0 = time.time(); DIA = 180; SEEDS = (0, 1, 2); AID = {"DCLP3", "DCLP5", "Flair", "IOBP2", "Loop", "PEDAP", "AZT1D", "CTR3"}
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT; cfg = json.load(open("results/stage1_config.json")); THR_S = json.load(open("results/e28_screener.json"))["THR_S"]
fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
MC = json.load(open("results/timefix/stage1_noclock.json")); IDX = [MC["all_cols"].index(c) for c in MC["cols"]]; net = M.TinyMLP(len(IDX), 1); net.load_state_dict(torch.load("results/timefix/stage1_noclock.pt")["0"]); net.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
PIPE = Pipe(MC["cols"], np.array(MC["mu"])[IDX], np.array(MC["sd"])[IDX], net, kf, lim, nets)
def load(role, n, pick, grp):
    p = ES.pick_persons_group(a, SP, role, n, pick, grp); p = p[p.dataset == "metabonet"]; return ES.load_series(p, a, SP, role, PR.MAX_DAYS)
def usable(series):
    ss = [s for s in series if int(s.sampling_min.iloc[0]) == 5]; out = []
    for s, f in zip(ss, I.frames_for(ss, DIA)):
        day = s.timestamp.dt.normalize(); cov = pd.Series(f.ins_ok.to_numpy()).groupby(day.to_numpy()).mean(); k = day.isin(cov[cov >= 0.7].index).to_numpy()
        if k.sum(): out.append(s[k].reset_index(drop=True))
    return out
filt = usable(load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1))
dec = usable(load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 4) + load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 5) + load("val", 8, PR.VAL_PICK_SEED, 3))
log("FILT", len(filt), "persons;", "decision", len(dec), "persons;", pd.Series([str(s.patient_id.iloc[0]).split("_")[0] for s in dec]).value_counts().to_dict())
def ins_matrix(series, frames, outs, arm):
    """per series: (n, k) insulin (and carbs) features for ALL rows; NaN where undefined"""
    res = []
    for s, f, o in zip(series, frames, outs):
        g = o.glucose_obs.to_numpy(float); e = f.eff.to_numpy(float); cols = [f[c].to_numpy(np.float32) for c in I.INS_COLS + ["ins360_n"]]
        e60 = pd.Series(e).rolling(12, min_periods=1).sum().to_numpy(); e180 = pd.Series(e).rolling(36, min_periods=1).sum().to_numpy()
        r60 = (g - pd.Series(g).shift(12).to_numpy()) / 10.0 - e60; r180 = (g - pd.Series(g).shift(36).to_numpy()) / 10.0 - e180
        cols += [e60.astype(np.float32), e180.astype(np.float32), r60.astype(np.float32), r180.astype(np.float32)]
        if arm == "A2": cols += [f[c].to_numpy(np.float32) for c in I.CARB_COLS]
        res.append(np.stack(cols, 1))
    return res
def rows(outs, frames, R, sel_fn):
    sel = [sel_fn(r) for r in R]; X, SS, WW = PIPE.rows_matrix(outs, R, sel); out = {"A0": X}
    for arm in ("A1", "A2"):
        M_ = ins_matrix(outs, frames, outs, arm); extra = np.concatenate([M_[i][sel[i]] for i in range(len(outs)) if len(sel[i])]) if len(SS) else np.zeros((0, 0)); out[arm] = np.concatenate([X, extra], 1)
    return out, SS, WW, sel
# ---- train the three arms on FILT rows flagged by the screener
frames_f = I.frames_for(filt, DIA); XT = {k: [] for k in ("A0", "A1", "A2")}; YT = []
for sd_ in (110, 111):
    o, e = ES.inject_all(filt, sd_); R = PIPE.per_series(o, e); out, SS, WW, sel = rows(o, frames_f, R, lambda r: np.flatnonzero((r["p"] >= THR_S) & r["valid"] & ~r["drift"]))
    for k in XT: XT[k].append(out[k])
    YT.append(np.concatenate([R[i]["pos"][sel[i]] for i in range(len(R)) if len(sel[i])]))
YT = np.concatenate(YT); XT = {k: np.concatenate(v) for k, v in XT.items()}; log("filter training rows", len(YT), "positives", int(YT.sum()))
MODELS = {(k, sd): xgb.XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=sd, eval_metric="logloss", verbosity=0).fit(XT[k], YT) for k in XT for sd in SEEDS}
log("trained", len(MODELS)); del XT
# ---- decision persons
frames_d = I.frames_for(dec, DIA); od, ed = ES.inject_all(dec, 500); Rd = PIPE.per_series(od, ed); outd, SSd, WWd, seld = rows(od, frames_d, Rd, lambda r: np.flatnonzero((r["p"] >= THR_S) & r["valid"]))
pid = [str(s.patient_id.iloc[0]) for s in od]; valid = [~np.isnan(s.glucose_obs.to_numpy(float)) for s in od]; E.TIMEOUT_MIN.clear(); rows_c = []
def count(arm, sd, g, alarm_ser, alarm_row):
    for k, (s, ev) in enumerate(zip(od, ed)):
        al = np.zeros(len(s), bool); al[alarm_row[alarm_ser == k]] = True; r = E.evaluate_series(s, ev, al); base = dict(arm=arm, seed=sd, g=g, pid=pid[k])
        rows_c.append(dict(base, type="__fa__", n_events=0, n_det=0, fa=r["n_eps"] - r["true_eps"], days=r["n_days"]))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows_c.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), fa=0, days=0))
for (arm, sd), m in MODELS.items():
    sc = m.predict_proba(outd[arm])[:, 1]; grid = np.unique(np.quantile(sc, 1 - np.logspace(0, -2.3, 40)))
    for g, t in enumerate(grid): pas = persist(sc >= t, SSd, WWd); count(arm, sd, g, SSd[pas], WWd[pas])
    log(arm, sd, "scored")
C = pd.DataFrame(rows_c); C.to_csv("results/e33_counts.csv.gz", index=False); log("counts", len(C))
