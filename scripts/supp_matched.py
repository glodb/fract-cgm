"""SUPPLEMENT (post hoc, NOT a locked result): matched-false-alarm curves on the TEST persons, 15 min by default (SUPP_RATES=5,15 adds 5 min), for stage 1 alone, the cascade, Kalman + chi-square, CUSUM, Isolation Forest and both autoencoders.
Each method's threshold is swept along its OWN test-score curve, so recall is read at equal realised false alarms (0.1, 0.2, 0.5 per patient-day, by interpolation). Label every use: "thresholds set post hoc on test scores, not locked".
Re-uses the locked models of scripts/final_table.py (stage 1 and the autoencoders as saved; the XGBoost filter is retrained with the same data, settings and seed; the screener threshold is checked against results/final_thresholds.json).
Output results/supp_matched_counts.csv.gz (per person; not for publication). Summarise with scripts/supp_summarise.py."""
import sys, json, time, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, xgboost as xgb
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, baselines as B
from src.cascade import Pipe, persist
from src.autoenc import AE
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
DRY = os.environ.get("FINAL_DRY") == "1"      # smoke test: timefix stage-1 stand-in, 2 injection seeds on validation-role group 4 (NOT test persons), writes results/dry_*
if not DRY:
    assert os.path.exists("results/final_table_done.txt"), "the locked test pass must have finished first"
OUT = "results/dry_" if DRY else "results/final_"
TARGETS = (0.1, 0.2, 0.3, 0.5); TO = {int(k): float(v) for k, v in json.load(open("results/device_timeout.json"))["timeout_min"].items()}
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
if DRY:
    MC = json.load(open("results/timefix/stage1_noclock.json")); ix = [MC["all_cols"].index(c) for c in MC["cols"]]; cols = MC["cols"]; MU, SD = np.array(MC["mu"])[ix], np.array(MC["sd"])[ix]
    net = M.TinyMLP(len(cols), 1); net.load_state_dict(torch.load("results/timefix/stage1_noclock.pt")["0"]); net.eval()
else:
    sm = torch.load("results/stage1_models.pt", weights_only=False)["cutoff"]; ALL = F.ALL_COLS + Fc.FC_COLS + Fc.FCL_COLS; ix = sm["cols"]; cols = [ALL[i] for i in ix]
    assert cols == F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS and "hour_sin" not in cols and len(cols) == 27
    MU, SD = np.array(cfg["scaler_mu"])[ix], np.array(cfg["scaler_sd"])[ix]; net = M.TinyMLP(len(cols), 1); net.load_state_dict(sm["states"][0]); net.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
PIPE = Pipe(cols, MU, SD, net, kf, lim, nets)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick, grp): return ES.load_series(ES.pick_persons_group(a, SP, role, n, pick, grp), a, SP, role, PR.MAX_DAYS)
# ---- baselines trained on clean training persons (same persons as the baseline scripts)
train0 = ES.load_series(ES.pick_persons(a, SP, "train", PR.TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, SP, "train", PR.MAX_DAYS)
ITF = {st: B.IForest(st, fp_rate=0.005).fit([s for s in train0 if int(s.sampling_min.iloc[0]) == st]) for st in (5, 15)}
AEM = {"autoencoder_small": AE.load("results/e30/ae_small.pt"), "autoencoder_large": AE.load("results/e30/ae_large.pt")}; AE_TH = json.load(open("results/e30/ae_thresholds.json")); log("baselines ready (autoencoders and their DEV1 thresholds were locked in E30)")
def evalcounts(name, ser, row, o, e, step_, pid_, tmo):
    E._TO_CACHE.clear(); E.TIMEOUT_MIN.clear()
    if tmo: E.TIMEOUT_MIN.update(TO)
    rows = []
    for i, (s, ev) in enumerate(zip(o, e)):
        al = np.zeros(len(s), bool); al[row[ser == i]] = True; r = E.evaluate_series(s, ev, al); base = dict(model=name, timeout=int(tmo), rate=int(step_[i]), pid=pid_[i])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_det_any=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_det_any=int(gg.detected_any.sum()), n_eps=0, true_eps=0, days=0))
    E.TIMEOUT_MIN.clear(); E._TO_CACHE.clear(); return rows
def fa_of(rows): f = pd.DataFrame(rows); f = f[f.type == "__fa__"]; return (f.n_eps.sum() - f.true_eps.sum()) / max(f.days.sum(), 1)
def scores_all(o, R):
    """per-method score arrays over all rows (concatenated), NaN where undefined"""
    off = np.r_[0, np.cumsum([len(r["p"]) for r in R])]; out = {"stage1_alone": np.concatenate([r["p"] for r in R]), "kalman_chi2": np.concatenate([r["kal"] for r in R])}
    for k, m_ in AEM.items(): out[k] = np.concatenate([m_.score(s) for s in o])
    isf = []
    for s, r in zip(o, R):
        st = int(s.sampling_min.iloc[0]); Fm = B.features_for([s], "glucose_obs", st)[0]; isf.append(-ITF[st].m.score_samples(Fm.fillna(ITF[st].med).to_numpy()))
    out["iforest"] = np.concatenate(isf); return out, off
def cusum_alarm(o, h):
    ser, row = [], []
    for i, s in enumerate(o):
        step = int(s.sampling_min.iloc[0]); Z = np.concatenate([x for x in [F_z[id(s)]]]); r_ = np.flatnonzero(B.cusum(Z, 0.5, h)); ser.append(np.full(len(r_), i)); row.append(r_)
    return np.concatenate(ser).astype(int), np.concatenate(row).astype(int)
F_z = {}
def zs(o, R): 
    for s, r in zip(o, R): F_z[id(s)] = r["z"]
# the Kalman innovations z are needed by CUSUM: add to Pipe results via a tiny wrapper
_old = PIPE.per_series
def per_series_z(outs, evs):
    res = _old(outs, evs); feats = F.build_features(outs, kf, lim)
    for r, f in zip(res, feats): r["z"] = f.k_z.to_numpy(float)
    return res
PIPE.per_series = per_series_z
# ---- FILT: screener threshold + filter
FILT = []
for sd_ in (110, 111):
    ser = load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1); o, e = ES.inject_all(ser, sd_); FILT.append((o, e, PIPE.per_series(o, e)))
outs = [s for (o, e, R) in FILT for s in o]; evs = [x for (o, e, R) in FILT for x in e]; ps = [r for (o, e, R) in FILT for r in R]
pall = np.concatenate([r["p"][r["valid"]] for r in ps]); GRID = np.quantile(pall, 1 - np.logspace(np.log10(0.30), np.log10(0.002), 30))
def f_eval(t): E.TIMEOUT_MIN.clear(); return E.summarise(outs, evs, [(r["p"] >= t) & r["valid"] for r in ps])["flat"]["event_recall"]
with Pool(8) as pool: rc = pool.map(f_eval, list(GRID))
j = int(np.argmin(np.abs(np.array(rc) - 0.55))); THR_S = float(GRID[j]); log("screener threshold", THR_S, "FILT recall", rc[j])
XT, YT = [], []
for (o, e, R) in FILT:
    sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"] & ~r["drift"]) for r in R]; X, _, _ = PIPE.rows_matrix(o, R, sel); XT.append(X); YT.append(np.concatenate([R[i]["pos"][sel[i]] for i in range(len(R)) if len(sel[i])]))
XT = np.concatenate(XT); YT = np.concatenate(YT)
FLT = xgb.XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss", verbosity=0).fit(XT, YT); del FILT, XT

assert abs(THR_S - json.load(open("results/final_thresholds.json"))["THR_S"]) < 1e-9, "screener threshold differs from the locked one"
RATES = [int(x) for x in os.environ.get("SUPP_RATES", "15").split(",")]
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS); test = [s for s in test if int(s.sampling_min.iloc[0]) in RATES]
log("test series", len(test), "rates", RATES)
def vecmk(v, off):
    def f(t): hit = np.flatnonzero((v >= t) & ~np.isnan(v)); ser = np.searchsorted(off, hit, side="right") - 1; return ser, hit - off[ser]
    return f
def grid(v, ok): return np.unique(np.quantile(v[ok & ~np.isnan(v)], 1 - np.logspace(np.log10(0.2), np.log10(0.0003), 36)))
def worker(seed):
    o, e = ES.inject_all(test, seed); R = PIPE.per_series(o, e); zs(o, R); step_ = [r["step"] for r in R]; pid_ = [str(s.patient_id.iloc[0]) for s in o]; S, off = scores_all(o, R); V = np.concatenate([r["valid"] for r in R]); rows = []
    sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R]; X, SS, WW = PIPE.rows_matrix(o, R, sel); s = FLT.predict_proba(X)[:, 1]
    for tmo in (False, True):
        for m in ("stage1_alone", "kalman_chi2", "autoencoder_small", "autoencoder_large", "iforest"):
            v = np.where(V, S[m], np.nan)
            for g, t in enumerate(grid(v, V)): rows += [dict(r, seed=seed, g=g) for r in evalcounts(m, *vecmk(v, off)(t), o, e, step_, pid_, tmo)]
        for g, t in enumerate(np.unique(np.quantile(s, 1 - np.logspace(0, -2.3, 40)))):
            pas = persist(s >= t, SS, WW); rows += [dict(r, seed=seed, g=g) for r in evalcounts("cascade", SS[pas], WW[pas], o, e, step_, pid_, tmo)]
        for g, h in enumerate((1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40)): rows += [dict(r, seed=seed, g=g) for r in evalcounts("cusum", *cusum_alarm(o, float(h)), o, e, step_, pid_, tmo)]
    log("seed", seed, "done"); return rows
out = [worker(sd_) for sd_ in PR.EVAL_SEEDS]
pd.DataFrame([r for x in out for r in x]).to_csv("results/supp_matched_counts.csv.gz", index=False); log("wrote results/supp_matched_counts.csv.gz")
