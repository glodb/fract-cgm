"""Step 4c: stage 1 = physical rules + window features + forecast residual (tiny MLP forecaster) -> tiny MLP, with three uncertainty options.
The Kalman features were DROPPED from the deployed model (ablation `abl_with_kalman` is the evidence; Kalman + chi-square stays a baseline).
Same test persons and the same 10 injection seeds as every other method (src/protocol.py).
Outputs results/stage1_*.csv.
Usage: run_stage1.py            -> single split (results/, data/interim/)
       run_stage1.py FOLD       -> patient-level CV fold FOLD (0-4): results/cv/fold<k>/, data/interim/cv/fold<k>/ (also scores the
                                   5->15 min downsampled copies of the 5-min test series, evaluation only)."""
import json, sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, baselines as B, evaluate as E, protocol as PR, bootstrap as Bo
from src import stage1_features as F, stage1_models as M, forecaster as Fc, cvsets as CV
import os

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

FOLD = int(sys.argv[1]) if len(sys.argv) > 1 else None
OUT, TMP = ("results", "data/interim") if FOLD is None else (f"results/cv/fold{FOLD}", f"data/interim/cv/fold{FOLD}")
if os.environ.get("STAGE1_RERUN_DIR"): OUT = TMP = os.environ["STAGE1_RERUN_DIR"]   # reproduction run: write everything to a scratch dir, never over results/
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
if FOLD is None:
    train = ES.load_series(ES.pick_persons(a, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, SP, "train", PR.MAX_DAYS)
    val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
    test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
else:
    tab = CV.build_table(a); ptr, pva, pte = CV.split(tab, FOLD)
    train, val, test = CV.load(ptr, a), CV.load(pva, a), CV.load(pte, a)
    test_ds = CV.downsample(test)
log(f"series: train {len(train)}, val {len(val)}, test {len(test)}")

# ---- constants fitted on CLEAN TRAIN data only (they live on the device)
kf = {st: B.fit_kalman([s for s in train if int(s.sampling_min.iloc[0]) == st], st) for st in (5, 15)}
lim = F.fit_rate_limits(train); log("kalman", kf, "rate limits", lim)

gcol = lambda s_: s_.glucose_mgdl.where(~s_.is_gap).to_numpy(float)
nets = Fc.fit_forecasters(train, val, gcol)                      # trained on CLEAN train/val series only
nets_lin = Fc.fit_forecasters(train, val, gcol, kind="linear")
import torch; torch.save({"mlp": {k: v.state_dict() for k, v in nets.items()}, "linear": {k: v.state_dict() for k, v in nets_lin.items()}}, OUT + "/forecaster_nets.pt")
ALL = F.ALL_COLS + Fc.FC_COLS + Fc.FCL_COLS
def featurise(series_list, evs_list=None):
    feats = F.build_features(series_list, kf, lim)
    return [pd.concat([f, c, l], axis=1) for f, c, l in zip(feats, Fc.features(series_list, nets), Fc.features(series_list, nets_lin, "_lin"))]

def stack(series_list, feats, sc=None, for_training=False):
    Xs, ys, ms, steps = [], [], [], []
    for s, f in zip(series_list, feats):
        y, m = F.labels_and_mask(s, for_training)
        Xs.append(sc.transform(f) if sc else f); ys.append(y); ms.append(m); steps.append(np.full(len(s), int(s.sampling_min.iloc[0])))
    return Xs, ys, ms, steps

# ---- training / validation data
tr_out = [o for sd in PR.NN_TRAIN_INJ_SEEDS for o in ES.inject_all(train, sd)[0]]
va_out, va_ev = ES.inject_all(val, PR.NN_VAL_INJ_SEED)
tr_f, va_f = featurise(tr_out), featurise(va_out)
sc = F.Scaler().fit(tr_f)
Xtr, ytr, mtr, _ = stack(tr_out, tr_f, sc, True); Xva, yva, mva, _ = stack(va_out, va_f, sc, False)
_, _, mva_train, _ = stack(va_out, va_f, sc, True)
cat = lambda L, m: np.concatenate([x[mm] for x, mm in zip(L, m)])
XTR, YTR = cat(Xtr, mtr), cat(ytr, mtr); XVA, YVA = cat(Xva, mva_train), cat(yva, mva_train)
log(f"train rows {len(XTR)} (positive {YTR.mean():.3f}), val rows {len(XVA)} (positive {YVA.mean():.3f})")

BASE = F.RULE_COLS + F.WINDOW_COLS
cols = {"full": BASE + Fc.FC_COLS,                       # DEPLOYED: rules + window + MLP forecast residual
        "no_forecaster": BASE, "with_kalman": BASE + F.KALMAN_COLS, "with_linear": BASE + Fc.FCL_COLS,
        "no_rules": F.WINDOW_COLS + Fc.FC_COLS, "no_window": F.RULE_COLS + Fc.FC_COLS}
ix = {k: [ALL.index(c) for c in v] for k, v in cols.items()}
log("deployed features:", len(ix["full"]), "of", len(ALL))

# ---- train all models (inputs = the columns of that variant only)
models = {}
S = lambda X, k: X[:, ix[k]]
models["cutoff"] = ("cutoff", [M.train_one("cutoff", S(XTR, "full"), YTR, S(XVA, "full"), YVA, seed=0)], ix["full"])
models["evidential"] = ("evidential", [M.train_one("evidential", S(XTR, "full"), YTR, S(XVA, "full"), YVA, seed=0)], ix["full"])
models["ensemble5"] = ("ensemble", [M.train_one("cutoff", S(XTR, "full"), YTR, S(XVA, "full"), YVA, seed=s) for s in range(5)], ix["full"])
models["ensemble3"] = ("ensemble", models["ensemble5"][1][:3], ix["full"])
for k in ("no_forecaster", "with_kalman", "with_linear", "no_rules", "no_window"):
    models[f"abl_{k}"] = ("cutoff", [M.train_one("cutoff", S(XTR, k), YTR, S(XVA, k), YVA, seed=0)], ix[k])
log("trained", {k: v[1][0].n_params() for k, v in models.items()})

def scores(name, X, thr=None):
    kind, ms_, cols_ = models[name]
    return M.predict(kind, ms_, X[:, cols_], thr)

RULES = ["r_frozen", "r_range", "r_rate", "r_pisa"]
def rule_alarm(Fr):  # hard physical rules only (no learning)
    return Fr[RULES].to_numpy().max(1) > 0

def alarms_from(series_list, feats, sc_list, thr):
    out = []
    for s, f, p in zip(series_list, feats, sc_list):
        valid = ~np.isnan(s.glucose_obs.to_numpy(float)); out.append((p >= thr) & valid)
    return out

# ---- alert threshold per model from VALIDATION: lowest threshold with val false alarms/day <= target
def pick_threshold(p_list):
    cand = np.unique(np.quantile(np.concatenate(p_list), np.linspace(0.80, 0.9995, 40)))
    best = cand[-1]
    for thr in cand:                                              # ascending: first one that satisfies the target
        r = E.summarise(va_out, va_ev, alarms_from(va_out, va_f, p_list, thr))["flat"]
        if r["false_alarms_per_day"] <= PR.ALERT_TARGET_FA_PER_DAY:
            best = thr; break
    return float(best)

thr, val_p, val_u = {}, {}, {}
for name in models:
    p_list = []
    for X_, m_ in zip(Xva, mva):
        p_list.append(scores(name, X_)[0])
    val_p[name] = p_list; thr[name] = pick_threshold(p_list)
    val_u[name] = [scores(name, X_, thr[name])[1] for X_ in Xva]
log("thresholds", {k: round(v, 4) for k, v in thr.items()})
np.savez_compressed(TMP + "/stage1_val_series_preds.npz", thr_cutoff=thr["cutoff"], thr_abl_no_forecaster=thr["abl_no_forecaster"],
                    **{f"{n}_p": np.concatenate([x[m] for x, m in zip(val_p[n], mva)]) for n in ("cutoff", "abl_no_forecaster")},
                    series=np.concatenate([np.full(m.sum(), i) for i, m in enumerate(mva)]), row=np.concatenate([np.flatnonzero(m) for m in mva]))   # validation scores with series/row index (for tuning combined detectors on validation persons)
import torch
torch.save({k: dict(kind=v[0], cols=v[2], states=[m.state_dict() for m in v[1]]) for k, v in models.items()}, OUT + "/stage1_models.pt")
np.savez_compressed(TMP + "/stage1_val_preds.npz", **{f"{n}_{w}": np.concatenate([x[m] for x, m in zip(val_d[n], mva)])
                                                          for n in ("cutoff", "evidential", "ensemble3", "ensemble5") for w, val_d in (("p", val_p), ("u", val_u))},
                    y=np.concatenate([y[m] for y, m in zip(yva, mva)]), step=np.concatenate([np.full(m.sum(), int(s_.sampling_min.iloc[0])) for s_, m in zip(va_out, mva)]))

# ---- test: same 10 seeds
def save_preds(path, outs, feats, Xs, ys, ms, pall):
    np.savez_compressed(path,
                        **{f"{n}_{w}": np.concatenate([x[m] for x, m in zip(pall[n][0 if w == "p" else 1], ms)])
                           for n in ("cutoff", "evidential", "ensemble3", "ensemble5") for w in ("p", "u")},
                        **{f"{n}_p": np.concatenate([x[m] for x, m in zip(pall[n][0], ms)]) for n in ("abl_no_forecaster", "abl_with_kalman", "abl_with_linear")},
                        rules=np.concatenate([rule_alarm(f)[m] for f, m in zip(feats, ms)]),
                        members=np.concatenate([np.stack([torch.sigmoid(mm(torch.from_numpy(X_[:, models["ensemble5"][2]])).squeeze(1)).detach().numpy()
                                                          for mm in models["ensemble5"][1]], 1)[m] for X_, m in zip(Xs, ms)]),
                        y=np.concatenate([y[m] for y, m in zip(ys, ms)]),
                        step=np.concatenate([np.full(m.sum(), int(s_.sampling_min.iloc[0])) for s_, m in zip(outs, ms)]),
                        series=np.concatenate([np.full(m.sum(), i) for i, m in enumerate(ms)]),
                        row=np.concatenate([np.flatnonzero(m) for m in ms]))

rows, per_rows, bytype, unc_rows, reasons = [], [], [], [], []
rd = lambda a: a.reshape(-1)
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(test, seed)
    feats = featurise(outs)
    Xs, ys, ms, steps = stack(outs, feats, sc)
    methods = {}
    methods["rules_only"] = [rule_alarm(f) & m for f, m in zip(feats, ms)]
    pall = {}
    for name in models:
        pl, ul = [], []
        for X_ in Xs:
            p, u = scores(name, X_, thr[name]); pl.append(p); ul.append(u)
        pall[name] = (pl, ul)
        methods[name] = alarms_from(outs, feats, pl, thr[name])
    for name, al in methods.items():
        r = E.summarise(outs, evs, al)
        steps_ = {}
        for stp in (5, 15):
            sel = [i for i, s in enumerate(outs) if int(s.sampling_min.iloc[0]) == stp]
            if not sel: continue
            rr = E.summarise([outs[i] for i in sel], [evs[i] for i in sel], [al[i] for i in sel])
            rows.append(dict(sampling_min=stp, inj_seed=seed, method=name, **rr["flat"]))
            per_rows.append(rr["per_series"].assign(sampling_min=stp, inj_seed=seed, method=name))
            bt = rr["by_type"].reset_index(); bt.insert(0, "method", name); bt.insert(0, "inj_seed", seed); bt.insert(0, "sampling_min", stp)
            bytype.append(bt)
    # uncertainty quality at the operating point (reading level, valid rows)
    for name in ("cutoff", "evidential", "ensemble3", "ensemble5"):
        pl, ul = pall[name]
        for stp in (5, 15):
            sel = [i for i, s in enumerate(outs) if int(s.sampling_min.iloc[0]) == stp]
            if not sel: continue
            p = np.concatenate([pl[i][ms[i]] for i in sel]); u = np.concatenate([ul[i][ms[i]] for i in sel]); y = np.concatenate([ys[i][ms[i]] for i in sel])
            err = ((p >= thr[name]) != (y > 0.5)).astype(float)
            d = dict(sampling_min=stp, inj_seed=seed, method=name, ece=M.ece(p, y), auroc_score=M.auroc(p, y),
                     auroc_unc_for_error=M.auroc(u, err), error_rate=err.mean())
            order = np.argsort(-u)
            for rate in PR.ESCALATION_RATES:
                k = int(rate * len(u)); keep = order[k:]
                d[f"error_rate_kept_esc{int(rate*100)}"] = err[keep].mean()
                d[f"pos_share_escalated_esc{int(rate*100)}"] = y[order[:k]].mean()
            unc_rows.append(d)
    # reason codes of full-model alarms vs true event type
    al = methods["cutoff"]
    for s, f, a_ in zip(outs, feats, al):
        idx = np.flatnonzero(a_)
        if len(idx) == 0: continue
        R = f.iloc[idx][RULES].to_numpy(); reason = np.where(R.max(1) > 0, np.array(RULES)[R.argmax(1)], "nn")
        reasons.append(pd.DataFrame(dict(inj_seed=seed, reason=reason, true_type=s.label_type.to_numpy()[idx])))
    save_preds(f"{TMP}/stage1_test_preds_seed{seed}.npz", outs, feats, Xs, ys, ms, pall)
    log("seed", seed, "done")

if FOLD is not None:       # scores of the 5->15 min downsampled copies (evaluation only; the models never saw them)
    for seed in PR.EVAL_SEEDS:
        outs, evs = ES.inject_all(test_ds, seed); feats = featurise(outs); Xs, ys, ms, steps = stack(outs, feats, sc)
        pall = {name: ([scores(name, X_, thr[name])[0] for X_ in Xs], [scores(name, X_, thr[name])[1] for X_ in Xs]) for name in models}
        save_preds(f"{TMP}/stage1_ds15_preds_seed{seed}.npz", outs, feats, Xs, ys, ms, pall)
    log("downsampled copies scored:", len(test_ds), "series")

R = pd.DataFrame(rows); R.to_csv(OUT + "/stage1_runs.csv", index=False)
PS = pd.concat(per_rows); PS.to_csv(OUT + "/stage1_per_series.csv", index=False)
CI = Bo.boot_ci(PS, ["sampling_min", "method"], Bo.EVENT_METRICS); CI.to_csv(OUT + "/stage1_ci.csv", index=False)
pd.concat(bytype).to_csv(OUT + "/stage1_by_type_runs.csv", index=False)
U = pd.DataFrame(unc_rows); U.to_csv(OUT + "/stage1_uncertainty_runs.csv", index=False)
pd.concat(reasons).groupby(["reason", "true_type"]).size().unstack(fill_value=0).to_csv(OUT + "/stage1_reason_vs_type.csv")
json.dump(dict(detect_within_min=E.DETECT_WITHIN_MIN, thresholds=thr, kalman=kf, rate_limits=lim, features=F.ALL_COLS, groups=F.GROUPS,
               params={k: v[1][0].n_params() for k, v in models.items()}, seeds=list(PR.EVAL_SEEDS),
               alert_target_fa_per_day=PR.ALERT_TARGET_FA_PER_DAY, scaler_mu=sc.mu.tolist(), scaler_sd=sc.sd.tolist()),
          open(OUT + "/stage1_config.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250)
num = ["event_recall", "delay_median_min", "false_alarms_per_day", "precision", "f1", "reading_tpr", "reading_fpr"]
print(R.groupby(["sampling_min", "method"])[num].mean().round(3).to_string())
print(U.groupby(["sampling_min", "method"]).mean(numeric_only=True).drop(columns="inj_seed").round(3).to_string())
