"""Unseen attack/fault types (leave-one-type-out), single split.
For each held-out type: retrain the DEPLOYED stage 1 (rules + window + MLP forecast residual -> tiny MLP, same features, same forecaster,
same architecture, drift rows excluded from the loss) with that type removed from the TRAINING injections (seeds 100/101) AND the
VALIDATION injections (seed 200). Each model's alert threshold is set on the validation persons (pooled false alarms/day) to 0.3 and 0.5.
Test: usual test persons, injection seeds 1-10, ALL types injected. Nothing is tuned on test persons.
The forecaster, the Kalman/rate-limit constants and the rules are fitted on CLEAN data, so they are identical for every model.
Removing a type from the injection list keeps the number of events; the freed slots go to the remaining types.
Outputs: results/loto_thresholds.csv, results/loto_counts.csv (per patient/seed/type counts; per-patient, not for publication), data/interim/loto_scores_seed*.npz (test scores for the curve analysis).
Run scripts/summarise_loto.py afterwards for the bootstrap tables.
Usage: run_loto.py [attacks|faults|all]   (default all)"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from src import evalset as ES, evaluate as E, protocol as PR, inject as I, baselines as B
from src import stage1_features as F, stage1_models as M, forecaster as Fc

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

TARGETS = (0.3, 0.5)
# name -> (types removed from training and validation, types reported as "held out")
SPECS = {"all_types": ([], [])}
ATT = {"bias": (["bias"], ["bias"]), "ramp": (["ramp"], ["ramp"]), "replay": (["replay"], ["replay"]), "delay": (["delay"], ["delay"]),
       "stealthy_meal": (["stealthy_meal"], ["stealthy_meal"]),
       "hypo_masking": (["hypo_masking", "hypo_masking_naive"], ["hypo_masking", "hypo_masking_naive"]),      # both versions removed (the plateau version would teach the clamp)
       "hypo_masking_real_only": (["hypo_masking"], ["hypo_masking"])}                                       # only the shape-preserving version removed
FLT = {"pisa": (["pisa"], ["pisa"]), "frozen": (["frozen"], ["frozen"]), "noise_spike": (["noise_spike"], ["noise_spike"])}
# dropout (no scored rows: the device sees no reading) and drift (rows are excluded from the training loss) cannot be held out in a meaningful way
which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("attacks", "all"): SPECS.update(ATT)
if which in ("faults", "all"): SPECS.update(FLT)

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
train = ES.load_series(ES.pick_persons(a, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, SP, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
log(f"series: train {len(train)}, val {len(val)}, test {len(test)}")

kf = {st: B.fit_kalman([s for s in train if int(s.sampling_min.iloc[0]) == st], st) for st in (5, 15)}
lim = F.fit_rate_limits(train)
gcol = lambda s_: s_.glucose_mgdl.where(~s_.is_gap).to_numpy(float)
nets = Fc.fit_forecasters(train, val, gcol)
nets_lin = Fc.fit_forecasters(train, val, gcol, kind="linear")
ALL = F.ALL_COLS + Fc.FC_COLS + Fc.FCL_COLS
def featurise(series_list):
    feats = F.build_features(series_list, kf, lim)
    return [pd.concat([f, c, l], axis=1) for f, c, l in zip(feats, Fc.features(series_list, nets), Fc.features(series_list, nets_lin, "_lin"))]
BASE = F.RULE_COLS + F.WINDOW_COLS
IX = [ALL.index(c) for c in BASE + Fc.FC_COLS]                  # DEPLOYED columns
RULES = ["r_frozen", "r_range", "r_rate", "r_pisa"]
rule_alarm = lambda Fr: Fr[RULES].to_numpy().max(1) > 0

def inject_types(series_list, seed, types):
    outs, evs = [], []
    for s in series_list:
        o, e = I.inject_series(s, seed=seed, types=types); outs.append(o); evs.append(e)
    return outs, evs

def stack(series_list, feats, sc, for_training):
    Xs, ys, ms = [], [], []
    for s, f in zip(series_list, feats):
        y, m = F.labels_and_mask(s, for_training); Xs.append(sc.transform(f)); ys.append(y); ms.append(m)
    return Xs, ys, ms
cat = lambda L, m: np.concatenate([x[mm] for x, mm in zip(L, m)])
valid = lambda s: ~np.isnan(s.glucose_obs.to_numpy(float))

models, thr_rows = {}, []
for name, (removed, _) in SPECS.items():
    types = [t for t in I.ALL_TYPES if t not in removed]
    tr_out = [o for sd in PR.NN_TRAIN_INJ_SEEDS for o in inject_types(train, sd, types)[0]]
    va_out, va_ev = inject_types(val, PR.NN_VAL_INJ_SEED, types)
    tr_f, va_f = featurise(tr_out), featurise(va_out)
    sc = F.Scaler().fit(tr_f)
    Xtr, ytr, mtr = stack(tr_out, tr_f, sc, True); Xva, yva, mva = stack(va_out, va_f, sc, False); _, _, mva_tr = stack(va_out, va_f, sc, True)
    XTR, YTR = cat(Xtr, mtr)[:, IX], cat(ytr, mtr); XVA, YVA = cat(Xva, mva_tr)[:, IX], cat(yva, mva_tr)
    net = M.train_one("cutoff", XTR, YTR, XVA, YVA, seed=0)
    pv = [M.predict("cutoff", [net], X[:, IX])[0] for X in Xva]
    cand = np.unique(np.quantile(np.concatenate(pv), np.r_[np.linspace(0.50, 0.78, 15), np.linspace(0.80, 0.9995, 40)]))   # same grid as run_stage1.py plus lower quantiles, so a target is never met only because the grid starts too high
    thr, fa_val, n_removed = {}, {}, sum(int((o.label_type == t).any()) for o in va_out for t in removed)
    for c in cand:                                                       # ascending: first threshold within each target (same rule as run_stage1.py)
        if len(thr) == len(TARGETS): break
        fa = E.summarise(va_out, va_ev, [(p >= c) & valid(s) for s, p in zip(va_out, pv)])["flat"]["false_alarms_per_day"]
        for tg in TARGETS:
            if tg not in thr and fa <= tg: thr[tg] = float(c); fa_val[tg] = float(fa)
    for tg in TARGETS:
        if tg not in thr: thr[tg] = float(cand[-1]); fa_val[tg] = float("nan")
        thr_rows.append(dict(model=name, target_fa=tg, threshold=thr[tg], val_fa_per_day=fa_val[tg], train_rows=len(YTR), train_pos=float(YTR.mean()), removed_in_val=n_removed))
    models[name] = (net, sc, thr)
    log(f"trained {name:24s} removed={removed} rows={len(YTR)} pos={YTR.mean():.3f} thr={ {k: round(v, 4) for k, v in thr.items()} }")
    del tr_out, tr_f, Xtr, ytr, mtr, XTR, YTR
pd.DataFrame(thr_rows).to_csv("results/loto_thresholds.csv", index=False)

# ---- test: all types injected, seeds 1-10; features computed once per seed, scored by every model
steps = [int(s.sampling_min.iloc[0]) for s in test]
cnt = []
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(test, seed)
    feats = featurise(outs)
    P = {}
    for name, (net, sc, _) in models.items():
        P[name] = [M.predict("cutoff", [net], sc.transform(f)[:, IX])[0] for f in feats]
    np.savez_compressed(f"data/interim/loto_scores_seed{seed}.npz", **{n: np.concatenate([np.where(valid(s_), p, np.nan).astype(np.float32) for s_, p in zip(outs, P[n])]) for n in P})   # test scores (NaN = missing reading) for the curve analysis (scripts/run_loto_curve.py)
    methods = {("rules_only", None): [rule_alarm(f) & valid(s) for f, s in zip(feats, outs)]}
    for name, (_, _, thr) in models.items():
        for tg in TARGETS:
            methods[(name, tg)] = [(p >= thr[tg]) & valid(s) for s, p in zip(outs, P[name])]
    for (name, tg), als in methods.items():
        for i, (s, e, al) in enumerate(zip(outs, evs, als)):
            r = E.evaluate_series(s, e, al); ev = r["events"]
            base = dict(model=name, target_fa=tg if tg is not None else 0.0, sampling_min=steps[i], pid=str(s.patient_id.iloc[0]), inj_seed=seed)
            cnt.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
            for typ, g in (ev.groupby("type") if len(ev) else []):
                cnt.append(dict(base, type=typ, n_events=len(g), n_det=int(g.detected.sum()), n_eps=0, true_eps=0, days=0))
    log("test seed", seed, "done")
pd.DataFrame(cnt).to_csv("results/loto_counts.csv", index=False)
log("wrote results/loto_counts.csv, results/loto_thresholds.csv")
