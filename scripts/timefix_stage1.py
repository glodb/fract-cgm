"""Confound fix (onset times made uniform in src/inject.py): retrain stage 1 WITH and WITHOUT the clock inputs (hour_sin, hour_cos), 3 training seeds each,
on the NEW injections. VALIDATION PERSONS ONLY: test persons are never loaded. Same recipe as scripts/run_stage1.py (clean-trained forecaster reused, Kalman/rate-limit constants reused,
scaler refit on the new training features, drift rows excluded from the loss, early stopping on the validation loss, threshold = lowest candidate with validation FA/day <= 0.5).
Outputs results/timefix/{stage1_<tag>.pt, stage1_<tag>.json, stage1_variants_val.csv, baselines_val_*.csv}. Tags: clock (29 inputs), noclock (27 inputs)."""
import sys, json, time
sys.path.insert(0, ".")
import os; os.environ.setdefault("STAGE1_CLOCK", "on")      # these exploratory scripts index the 29-column layout (clock columns present)
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, baselines as B
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
COLS29 = F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS; CLOCK = ["hour_sin", "hour_cos"]
VARS = {"clock": COLS29, "noclock": [c for c in COLS29 if c not in CLOCK]}
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick): return ES.load_series(ES.pick_persons(a, SP, role, n, pick), a, SP, role, PR.MAX_DAYS)
train = load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED); val = load("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED)
def featurise(outs):
    feats = F.build_features(outs, kf, lim); fcs = Fc.features(outs, nets)
    return [pd.concat([f, c], axis=1) for f, c in zip(feats, fcs)]
tr_out = [o for sd in PR.NN_TRAIN_INJ_SEEDS for o in ES.inject_all(train, sd)[0]]; va_out, va_ev = ES.inject_all(val, PR.NN_VAL_INJ_SEED)
tr_f, va_f = featurise(tr_out), featurise(va_out); log("featurised", len(tr_out), len(va_out))
allc = list(tr_f[0].columns); sc = F.Scaler().fit([f[COLS29] for f in tr_f])
def mats(outs, feats, cols, for_training):
    X, Y, M_ = [], [], []
    for s, f in zip(outs, feats):
        y, m = F.labels_and_mask(s, for_training); X.append(sc.transform(f[COLS29])[:, [COLS29.index(c) for c in cols]]); Y.append(y); M_.append(m)
    return X, Y, M_
rows, store = [], {}
for tag, cols in VARS.items():
    Xtr, Ytr, Mtr = mats(tr_out, tr_f, cols, True); Xva, Yva, Mva = mats(va_out, va_f, cols, False); _, _, Mva_t = mats(va_out, va_f, cols, True)
    cat = lambda L, m: np.concatenate([x[mm] for x, mm in zip(L, m)])
    XTR, YTR, XVA, YVA = cat(Xtr, Mtr), cat(Ytr, Mtr), cat(Xva, Mva_t), cat(Yva, Mva_t)
    for seed in (0, 1, 2):
        m = M.train_one("cutoff", XTR, YTR, XVA, YVA, seed=seed); store[(tag, seed)] = m
        P = [torch.sigmoid(m(torch.from_numpy(x)).squeeze(1)).detach().numpy() for x in Xva]
        cand = np.unique(np.quantile(np.concatenate(P), np.r_[np.linspace(0.50, 0.78, 15), np.linspace(0.80, 0.9995, 40)]))
        def ev(t): return E.summarise(va_out, va_ev, [(p >= t) & ~np.isnan(s.glucose_obs.to_numpy(float)) for s, p in zip(va_out, P)])["flat"]
        with Pool(8) as pool: R = pool.map(ev, cand)
        thr = float(cand[-1])
        for t, r in zip(cand, R):
            if r["false_alarms_per_day"] <= PR.ALERT_TARGET_FA_PER_DAY: thr = float(t); break
        r = ev(thr); au = M.auroc(np.concatenate([p[mm] for p, mm in zip(P, Mva_t)]), cat(Yva, Mva_t))
        # recall at exactly 0.3 / 0.5 FA by interpolation along the swept thresholds
        fa = np.array([x["false_alarms_per_day"] for x in R]); rc = np.array([x["event_recall"] for x in R]); o = np.argsort(fa)
        rows.append(dict(tag=tag, seed=seed, n_inputs=len(cols), params=m.n_params(), val_auroc=au, thr=thr, val_recall_at_thr=r["event_recall"], val_fa_at_thr=r["false_alarms_per_day"],
                         recall_at_fa_0_3=float(np.interp(0.3, fa[o], rc[o])), recall_at_fa_0_5=float(np.interp(0.5, fa[o], rc[o])), recall_ex_drift_at_thr=r["event_recall_ex_drift"]))
        log(rows[-1])
    json.dump(dict(cols=cols, mu=sc.mu.tolist(), sd=sc.sd.tolist(), all_cols=COLS29, thresholds={str(s): next(r["thr"] for r in rows if r["tag"] == tag and r["seed"] == s) for s in (0, 1, 2)}), open(f"results/timefix/stage1_{tag}.json", "w"))
    torch.save({str(s): store[(tag, s)].state_dict() for s in (0, 1, 2)}, f"results/timefix/stage1_{tag}.pt")
V = pd.DataFrame(rows); V.to_csv("results/timefix/stage1_variants_val.csv", index=False); print(V.round(4).to_string(index=False))
print(V.groupby("tag")[["val_auroc", "recall_at_fa_0_3", "recall_at_fa_0_5", "val_recall_at_thr", "val_fa_at_thr"]].agg(["mean", "std"]).round(4).T.to_string())
