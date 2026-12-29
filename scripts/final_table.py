"""FINAL TABLE (single test pass): every method at the operating points 0.1, 0.2 and 0.5 false alarms per patient-day, 5 and 15 min separate,
with and without the device-level dropout timeout (same rule for every method), recall within 60 min (headline) and recall detected at any time during the event (+30 min grace; secondary).
Methods: rules only (single point), Kalman + chi-square, CUSUM, Isolation Forest, autoencoder baselines (small, large; E30, thresholds locked on DEV1), stage 1 alone (clock-free), cascade (E28 design).
All thresholds are set on DEV1 persons (validation-role group 1, inj seed 300; no timeout) with one rule: the lowest threshold whose false alarms per patient-day are <= target. The test persons choose nothing.
Cascade design (locked in results/test_pass_lock.json): screener = stage-1 score above the threshold giving recall ~0.55 on FILT persons (training-role group 1, seeds 110/111); XGBoost filter V2
(depth 4, 500 trees) trained on FILT; persistence (two consecutive passing readings). Autoencoder and Isolation Forest are trained on clean training persons.
Output: results/final_test_counts.csv.gz (per patient; not for publication), results/final_thresholds.json. Refuses to run twice."""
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
    assert os.path.exists("results/test_pass_lock.json"), "lock file missing"
    if os.path.exists("results/final_table_done.txt"): sys.exit("final table already produced once on the test persons")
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
# ---- DEV1: thresholds
ser1 = load("val", 8, PR.VAL_PICK_SEED, 1); o1, e1 = ES.inject_all(ser1, 300); R1 = PIPE.per_series(o1, e1); step1 = [r["step"] for r in R1]; pid1 = [str(s.patient_id.iloc[0]) for s in o1]; zs(o1, R1)
S1d, off1 = scores_all(o1, R1); V1 = np.concatenate([r["valid"] for r in R1]); sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R1]; X1, SS1, WW1 = PIPE.rows_matrix(o1, R1, sel); s1 = FLT.predict_proba(X1)[:, 1]
def vecmk(v, off):
    def f(t): hit = np.flatnonzero((v >= t) & ~np.isnan(v)); ser = np.searchsorted(off, hit, side="right") - 1; return ser, hit - off[ser]
    return f
def pick(cands, make):
    out = {}
    for tg in TARGETS:
        out[tg] = float(cands[-1])
        for t in cands:
            if fa_of(evalcounts("x", *make(t), o1, e1, step1, pid1, False)) <= tg: out[tg] = float(t); break
    return out
def grid(v): return np.unique(np.quantile(v[V1 & ~np.isnan(v)], 1 - np.logspace(np.log10(0.2), np.log10(0.0003), 36)))
THR = {m: pick(grid(S1d[m]), vecmk(np.where(V1, S1d[m], np.nan), off1)) for m in ("stage1_alone", "kalman_chi2", "iforest")}
for k, name in (("autoencoder_small", "ae_small"), ("autoencoder_large", "ae_large")): THR[k] = {tg: AE_TH[name][str(tg)] for tg in TARGETS}
THR["cascade"] = pick(np.unique(np.quantile(s1, 1 - np.logspace(0, -2.3, 40))), lambda t: (lambda pas: (SS1[pas], WW1[pas]))(persist(s1 >= t, SS1, WW1)))
def cus(h): return cusum_alarm(o1, h)
THR["cusum"] = {}
for tg in TARGETS:
    THR["cusum"][tg] = 40.0
    for h in (1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40):
        if fa_of(evalcounts("x", *cus(h), o1, e1, step1, pid1, False)) <= tg: THR["cusum"][tg] = float(h); break
json.dump(dict(THR_S=THR_S, filt_recall=rc[j], thresholds={k: {str(t): v for t, v in d.items()} for k, d in THR.items()}), open(OUT + "thresholds.json", "w"), indent=1); log("thresholds", THR)
del R1, X1
# ---- TEST
test = load("val", 8, PR.VAL_PICK_SEED, 4) if DRY else ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
SEEDS = (1, 2) if DRY else PR.EVAL_SEEDS
def worker(seed):
    o, e = ES.inject_all(test, seed); R = PIPE.per_series(o, e); zs(o, R); step_ = [r["step"] for r in R]; pid_ = [str(s.patient_id.iloc[0]) for s in o]; S, off = scores_all(o, R); V = np.concatenate([r["valid"] for r in R])
    sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R]; X, SS, WW = PIPE.rows_matrix(o, R, sel); s = FLT.predict_proba(X)[:, 1]; rows = []
    rule = np.concatenate([r["rule"] for r in R]) & V; hit = np.flatnonzero(rule); sr = np.searchsorted(off, hit, side="right") - 1
    for tmo in (False, True):
        rows += evalcounts("rules_only@point", sr, hit - off[sr], o, e, step_, pid_, tmo)
        for tg in TARGETS:
            for m in ("stage1_alone", "kalman_chi2", "autoencoder_small", "autoencoder_large", "iforest"):
                rows += evalcounts(f"{m}@{tg}", *vecmk(np.where(V, S[m], np.nan), off)(THR[m][tg]), o, e, step_, pid_, tmo)
            pas = persist(s >= THR["cascade"][tg], SS, WW); rows += evalcounts(f"cascade@{tg}", SS[pas], WW[pas], o, e, step_, pid_, tmo)
            rows += evalcounts(f"cusum@{tg}", *cusum_alarm(o, THR["cusum"][tg]), o, e, step_, pid_, tmo)
        scr = np.flatnonzero(V & (np.concatenate([r["p"] for r in R]) >= THR_S)); sr2 = np.searchsorted(off, scr, side="right") - 1; rows += evalcounts("screener_only@point", sr2, scr - off[sr2], o, e, step_, pid_, tmo)
    print(f"[{time.time()-t0:5.0f}s] seed {seed} done", flush=True); return [dict(r, seed=seed) for r in rows]
out = [worker(sd_) for sd_ in SEEDS]      # sequential: forking after torch/xgboost threads deadlocked the pool in the dry run
C = pd.DataFrame([r for o in out for r in o]).groupby(["model", "timeout", "rate", "pid", "type"], as_index=False)[["n_events", "n_det", "n_det_any", "n_eps", "true_eps", "days"]].sum()
C.to_csv(OUT + "test_counts.csv.gz", index=False); log("wrote", OUT + "test_counts.csv.gz", len(C))
if not DRY: open("results/final_table_done.txt", "w").write("final table produced once on the test persons\n")
