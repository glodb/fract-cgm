"""Does the injection leave a shortcut? Injected readings are floats (clean sensors report whole mg/dL, or multiples of 1.8 mg/dL for the
Shanghai data), so 'has decimals' separates many injected types from normal data for whole-number sources. Test: train the stage-2 XGBoost on
5-min windows twice, with injected values as they are, and rounded to each source's native resolution; score VALIDATION persons only.
Usage: python scripts/check_quantisation_shortcut.py"""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
from src import evalset as ES, protocol as PR, stage2 as S2
a_ = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
train = ES.load_series(ES.pick_persons(a_, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a_, SP, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a_, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a_, SP, "val", PR.MAX_DAYS)
def resolution(clean):
    v = clean[~np.isnan(clean)]
    if len(v) == 0: return 0.0
    for r in (1.0, 1.8):
        if np.mean(np.abs(v / r - np.round(v / r)) < 1e-4) > 0.97: return r
    return 0.0
def quantise(s):
    s = s.copy(); r = resolution(s.glucose_mgdl.where(~s.is_gap).to_numpy(float))
    if r > 0: s["glucose_obs"] = np.round(s.glucose_obs / r) * r
    return s
def build(series, seeds, pn, pe, q, rng):
    Ws, Ls = [], []
    for sd in seeds:
        outs, _ = ES.inject_all([s for s in series if int(s.sampling_min.iloc[0]) == 5], sd)
        for s in outs:
            s = quantise(s) if q else s
            W, lab, v = S2.series_windows(s, 5); k = v & (rng.random(len(lab)) < np.where(lab > 0, pe, pn)); Ws.append(W[k]); Ls.append(lab[k])
    return np.concatenate(Ws), np.concatenate(Ls)
for q in (False, True):
    rng = np.random.default_rng(0); Wtr, ytr = build(train, PR.NN_TRAIN_INJ_SEEDS, 0.08, 0.5, q, rng); Wva, yva = build(val, (PR.NN_VAL_INJ_SEED,), 0.08, 1.0, q, rng)
    cls = np.unique(ytr); mp = {c: i for i, c in enumerate(cls)}; c_ = np.bincount(ytr, minlength=len(S2.TYPES)) + 1; w = np.sqrt(c_.max() / c_)[ytr]
    m = xgb.XGBClassifier(objective="multi:softprob", n_estimators=200, max_depth=6, learning_rate=0.15, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=4, random_state=0)
    m.fit(S2.features(Wtr, 5), np.vectorize(mp.get)(ytr), sample_weight=w); P = np.zeros((len(Wva), len(S2.TYPES))); P[:, cls] = m.predict_proba(S2.features(Wva, 5)); pr = P.argmax(1); an = yva > 0
    print(f"quantised={q}: val AUROC {roc_auc_score(an, 1-P[:,0]):.3f}  false pos {np.mean(pr[~an]>0):.3f}  type acc (anomalous) {np.mean(pr[an]==yva[an]):.3f}")
    for t in ("drift", "pisa", "ramp", "stealthy_meal", "hypo_masking", "bias", "delay", "frozen"):
        k = yva == S2.TIX[t]; print(f"   {t:14s} recall {np.mean(pr[k]>0):.2f}  type acc {np.mean(pr[k]==yva[k]):.2f}  (n={k.sum()})")
