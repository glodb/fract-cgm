"""E32: insulin-aware stage 1 (feasibility, validation persons only; test persons never loaded). MetaboNet persons only (the only dataset family with insulin), 5-min series only, days with >= 70% usable insulin only.
All variants see EXACTLY the same filtered persons/days and the same injections; the baseline (B) is the current clock-free stage 1 with its forecaster retrained on these persons.
  B  baseline (no insulin) | I  insulin in forecaster + classifier (MAIN) | IC insulin + carbs in both | If insulin in forecaster only | Ic insulin in classifier only
DIA (3/4/5/6 h) chosen on TRAINING persons only: forecaster validation MSE on 20% held-out training persons (clean data).
Training persons: pick_persons(train, 24/source, seed 0); early stopping/validation persons: val-role group 0 (inj seed 200); comparison persons: DEV1 = val-role group 1 (inj seed 300; thresholds grid from DEV1 scores only) and DEV3 = training-role group 3 (never trained on; inj seed 310) as the EXTRA set for the open-loop/AID split, because DEV1 has only 5 open-loop persons. Training seeds 0-2 per variant.
Outputs: results/e32_*.csv, results/e32/*.pt. Every variant is appended to results/variant_log_all.csv."""
import sys, json, time, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, insulin as I
t0 = time.time(); os.makedirs("results/e32", exist_ok=True)
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
AID = {"DCLP3", "DCLP5", "Flair", "IOBP2", "Loop", "PEDAP", "AZT1D", "CTR3"}; DEV_INJ = 300; TARGETS = (0.1, 0.2, 0.5); SEEDS = (0, 1, 2)
cfg = json.load(open("results/stage1_config.json")); kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT; flog = []
def load(role, n, pick, grp):
    p = ES.pick_persons_group(a, SP, role, n, pick, grp); p = p[p.dataset == "metabonet"]; return ES.load_series(p, a, SP, role, PR.MAX_DAYS)
def usable(series, tag):
    """keep 5-min series and days with >= 70% non-missing insulin rows; log what is dropped"""
    out = []; Fr = I.frames_for([s for s in series if int(s.sampling_min.iloc[0]) == 5], 240)
    ss = [s for s in series if int(s.sampling_min.iloc[0]) == 5]
    for s in series:
        if int(s.sampling_min.iloc[0]) != 5: flog.append(dict(set=tag, patient_id=s.patient_id.iloc[0], reason="15-min series (E32 is 5-min only)", days=s.timestamp.dt.normalize().nunique())); 
    for s, f in zip(ss, Fr):
        day = s.timestamp.dt.normalize(); cov = pd.Series(f.ins_ok.to_numpy()).groupby(day.to_numpy()).mean(); good = cov[cov >= 0.7].index
        for d_ in cov[cov < 0.7].index: flog.append(dict(set=tag, patient_id=s.patient_id.iloc[0], reason="day with <70% usable insulin", days=1))
        k = day.isin(good).to_numpy()
        if k.sum(): out.append(s[k].reset_index(drop=True))
        else: flog.append(dict(set=tag, patient_id=s.patient_id.iloc[0], reason="no usable day: person dropped", days=0))
    return out
train = usable(load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 0), "train"); val0 = usable(load("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED, 0), "val0"); dev1 = usable(load("val", 8, PR.VAL_PICK_SEED, 1), "dev1"); dev3 = usable(load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 3), "dev3")
pd.DataFrame(flog).groupby(["set", "reason"], as_index=False).agg(rows=("patient_id", "size"), persons=("patient_id", "nunique"), days=("days", "sum")).to_csv("results/e32_filter_log.csv", index=False)
src_ = lambda L: pd.Series([str(s.patient_id.iloc[0]).split("_")[0] for s in L])
for nm, L in (("train", train), ("val0", val0), ("dev1", dev1), ("dev3", dev3)): log(nm, len(L), "persons", int(sum(len(s) for s in L) / 288), "days;", src_(L).value_counts().to_dict())
# ---------- DIA choice on training persons only
ids = sorted({str(s.patient_id.iloc[0]) for s in train}); held = set(ids[::5]); fit_s = [s for s in train if str(s.patient_id.iloc[0]) not in held]; held_s = [s for s in train if str(s.patient_id.iloc[0]) in held]
def samples(series, frames, cols, step=5):
    X, y = [], []
    for s, f in zip(series, frames):
        x0, yy, idx = Fc.make_samples(s.glucose_mgdl.where(~s.is_gap).to_numpy(float), s.timestamp.to_numpy(), step)
        if len(idx): X.append(np.concatenate([x0[:, :-1], f[cols].to_numpy(np.float32)[idx], x0[:, -1:]], 1) if cols else x0); y.append(yy)
    return np.concatenate(X), np.concatenate(y)
def fit_fc(tr, trf, va, vaf, cols, seed=0):
    Xt, yt = samples(tr, trf, cols); Xv, yv = samples(va, vaf, cols); m = Fc.train_forecaster(Xt, yt, Xv, yv, seed=seed)
    with torch.no_grad(): mse = float(torch.nn.functional.mse_loss(m(torch.from_numpy(Xv)), torch.from_numpy(yv)))
    return m, mse
rows = []
Xt0, yt0 = samples(fit_s, [None] * len(fit_s), []); Xv0, yv0 = samples(held_s, [None] * len(held_s), []); m0 = Fc.train_forecaster(Xt0, yt0, Xv0, yv0, seed=0)
with torch.no_grad(): rows.append(dict(dia_h="none (baseline forecaster)", held_out_mse=float(torch.nn.functional.mse_loss(m0(torch.from_numpy(Xv0)), torch.from_numpy(yv0)))))
for dia in (180, 240, 300, 360):
    ft, fv = I.frames_for(fit_s, dia), I.frames_for(held_s, dia); _, mse = fit_fc(fit_s, ft, held_s, fv, I.FC_INS, 0); rows.append(dict(dia_h=dia / 60, held_out_mse=mse)); log("DIA", dia / 60, mse)
D = pd.DataFrame(rows); D.to_csv("results/e32_dia_choice.csv", index=False); DIA = int(min((r for r in rows if isinstance(r["dia_h"], float)), key=lambda r: r["held_out_mse"])["dia_h"] * 60); log("DIA chosen (min) ", DIA)
# ---------- forecasters (trained on clean training persons, early stop on clean val0 persons)
FR = {nm: (I.frames_for(train, DIA), I.frames_for(val0, DIA), I.frames_for(dev1, DIA)) for nm in ("x",)}["x"]
trF, vaF, dvF = FR; dv3F = I.frames_for(dev3, DIA)
FCOLS = {"base": [], "ins": I.FC_INS, "insc": I.FC_INS + I.FC_CARB}; NETS = {}
for k, cols in FCOLS.items():
    Xt, yt = samples(train, trF, cols); Xv, yv = samples(val0, vaF, cols); NETS[k] = Fc.train_forecaster(Xt, yt, Xv, yv, seed=0); log("forecaster", k, NETS[k].n_params(), "params")
def fc_feats(series, frames, kind):
    out = []; net = NETS[kind]; cols = FCOLS[kind]
    for s, f in zip(series, frames):
        g = s.glucose_obs.to_numpy(float); n = len(g); X0, y, idx = Fc.make_samples(g, s.timestamp.to_numpy(), 5); res = np.zeros(n); ok = np.zeros(n)
        if len(idx):
            X = np.concatenate([X0[:, :-1], f[cols].to_numpy(np.float32)[idx], X0[:, -1:]], 1) if cols else X0
            res[idx] = np.clip((g[idx] - Fc.forecast(net, X)) / 10.0, -10, 10); ok[idx] = 1.0
        w = 12; cnt = pd.Series(ok).rolling(w, min_periods=1).sum().clip(lower=1)
        out.append(pd.DataFrame({"fc_res": res, "fc_absmax60": pd.Series(np.abs(res)).rolling(w, min_periods=1).max().to_numpy(), "fc_mean60": (pd.Series(res).rolling(w, min_periods=1).sum() / cnt).to_numpy(), "fc_ok": ok}).astype(np.float32))
    return out
VARS = {"B": ("base", []), "I": ("ins", I.INS_COLS), "IC": ("insc", I.INS_COLS + I.CARB_COLS), "If": ("ins", []), "Ic": ("base", I.INS_COLS)}
BASE = F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS; assert "hour_sin" not in BASE
def featurise(outs, frames, vk):
    kind, extra = VARS[vk]; f1 = F.build_features(outs, kf, lim); f2 = fc_feats(outs, frames, kind)
    return [pd.concat([x, y, z[extra]], axis=1) for x, y, z in zip(f1, f2, frames)]
tr_inj = [(o, fr) for sd in PR.NN_TRAIN_INJ_SEEDS for o, fr in zip(ES.inject_all(train, sd)[0], trF)]; va_out, va_ev = ES.inject_all(val0, PR.NN_VAL_INJ_SEED); dv_out, dv_ev = ES.inject_all(dev1, DEV_INJ); d3_out, d3_ev = ES.inject_all(dev3, 310); NDV = len(dv_out); dv_out = dv_out + d3_out; dv_ev = dv_ev + d3_ev; dvF = dvF + dv3F
tr_out = [o for o, _ in tr_inj]; tr_fr = [fr for _, fr in tr_inj]; log("injected", len(tr_out), len(va_out), len(dv_out))
step_pid = [str(s.patient_id.iloc[0]) for s in dv_out]; evset = np.array(["dev1"] * NDV + ["dev3"] * (len(dv_out) - NDV)); mode = np.array(["AID" if p.split("_")[0] in AID else "open" for p in step_pid])
MODELS = {}; SCORES = {}
for vk, (kind, extra) in VARS.items():
    cols = BASE + extra; ftr, fva, fdv = featurise(tr_out, tr_fr, vk), featurise(va_out, vaF, vk), featurise(dv_out, dvF, vk); sc = F.Scaler().fit([f[cols] for f in ftr])
    def mats(outs, feats, tr):
        X, Y, Mk = [], [], []
        for s, f in zip(outs, feats): y, m = F.labels_and_mask(s, tr); X.append(sc.transform(f[cols])); Y.append(y); Mk.append(m)
        return X, Y, Mk
    Xtr, Ytr, Mtr = mats(tr_out, ftr, True); Xva, Yva, Mva = mats(va_out, fva, True); Xdv, _, _ = mats(dv_out, fdv, False)
    cat = lambda L, m: np.concatenate([x[mm] for x, mm in zip(L, m)])
    for seed in SEEDS:
        m = M.train_one("cutoff", cat(Xtr, Mtr), cat(Ytr, Mtr), cat(Xva, Mva), cat(Yva, Mva), seed=seed); MODELS[(vk, seed)] = m
        SCORES[(vk, seed)] = [torch.sigmoid(m(torch.from_numpy(x)).squeeze(1)).detach().numpy() for x in Xdv]; log(vk, seed, "inputs", len(cols), "params", m.n_params())
    torch.save({str(s): MODELS[(vk, s)].state_dict() for s in SEEDS}, f"results/e32/stage1_{vk}.pt"); json.dump(dict(cols=cols, mu=sc.mu.tolist(), sd=sc.sd.tolist(), dia_min=DIA), open(f"results/e32/stage1_{vk}.json", "w"))
# ---------- DEV1 counts per person for a grid of thresholds
valid = [~np.isnan(s.glucose_obs.to_numpy(float)) for s in dv_out]; TASK = []
for key, P in SCORES.items():
    allp = np.concatenate([p[v] for p, v, e_ in zip(P, valid, evset) if e_ == "dev1"]); grid = np.unique(np.quantile(allp, 1 - np.logspace(np.log10(0.2), np.log10(0.0003), 36)))
    for g, t in enumerate(grid): TASK.append((key, g, float(t)))
def work(i):
    key, g, t = TASK[i]; P = SCORES[key]; rows = []
    for k, (s, ev) in enumerate(zip(dv_out, dv_ev)):
        r = E.evaluate_series(s, ev, (P[k] >= t) & valid[k]); base = dict(variant=key[0], seed=key[1], g=g, pid=step_pid[k], evset=evset[k])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, fa=r["n_eps"] - r["true_eps"], days=r["n_days"]))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), fa=0, days=0))
    return rows
E.TIMEOUT_MIN.clear()
with Pool(8) as pool: out = pool.map(work, range(len(TASK)), chunksize=4)
C = pd.DataFrame([r for x in out for r in x]); C.to_csv("results/e32_dev1_counts.csv.gz", index=False); log("DEV1 counts", len(C))
