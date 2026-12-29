"""Phone stage, check 2: is results/timefix/e28_filter_V2.json the filter of the locked final table?
Retrains the XGBoost filter with the exact settings of scripts/final_table.py (same persons, injection seeds 110/111, screener threshold rule, 500 trees, depth 4, seed 0) on the FILT persons ONLY,
and compares with V2: file hash, model content, scores on DEV1, and the four stored cascade thresholds (results/final_thresholds.json). No test person is loaded.
Writes only into results/phone/. The code below is copied from scripts/final_table.py (non-DRY branch) without the baselines; nothing is tuned."""
import sys, json, time, os, hashlib
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, xgboost as xgb
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E
from src.cascade import Pipe, persist
t0 = time.time(); OUT = "results/phone/"
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
TARGETS = (0.1, 0.2, 0.3, 0.5)
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
sm = torch.load("results/stage1_models.pt", weights_only=False)["cutoff"]; ALL = F.ALL_COLS + Fc.FC_COLS + Fc.FCL_COLS; ix = sm["cols"]; cols = [ALL[i] for i in ix]
assert cols == F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS and "hour_sin" not in cols and len(cols) == 27
MU, SD = np.array(cfg["scaler_mu"])[ix], np.array(cfg["scaler_sd"])[ix]; net = M.TinyMLP(len(cols), 1); net.load_state_dict(sm["states"][0]); net.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
PIPE = Pipe(cols, MU, SD, net, kf, lim, nets)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
assert "test" not in set(["train", "val"])
def load(role, n, pick, grp): assert role in ("train", "val"); return ES.load_series(ES.pick_persons_group(a, SP, role, n, pick, grp), a, SP, role, PR.MAX_DAYS)
def evalcounts(name, ser, row, o, e, step_, pid_, tmo):
    E._TO_CACHE.clear(); E.TIMEOUT_MIN.clear(); rows = []
    for i, (s, ev) in enumerate(zip(o, e)):
        al = np.zeros(len(s), bool); al[row[ser == i]] = True; r = E.evaluate_series(s, ev, al); base = dict(model=name, timeout=int(tmo), rate=int(step_[i]), pid=pid_[i])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_det_any=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
    E.TIMEOUT_MIN.clear(); E._TO_CACHE.clear(); return rows
def fa_of(rows): f = pd.DataFrame(rows); f = f[f.type == "__fa__"]; return (f.n_eps.sum() - f.true_eps.sum()) / max(f.days.sum(), 1)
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
XT = np.concatenate(XT); YT = np.concatenate(YT); log("filter training rows", XT.shape, "positives", int(YT.sum()))
FLT = xgb.XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss", verbosity=0).fit(XT, YT); del FILT
FLT.save_model(OUT + "filter_retrained.json"); V2 = xgb.XGBClassifier(); V2.load_model("results/timefix/e28_filter_V2.json")
ser1 = load("val", 8, PR.VAL_PICK_SEED, 1); o1, e1 = ES.inject_all(ser1, 300); R1 = PIPE.per_series(o1, e1); step1 = [r["step"] for r in R1]; pid1 = [str(s.patient_id.iloc[0]) for s in o1]
sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R1]; X1, SS1, WW1 = PIPE.rows_matrix(o1, R1, sel); sN = FLT.predict_proba(X1)[:, 1]; sV = V2.predict_proba(X1)[:, 1]; log("DEV1 screened rows", len(sN))
def pick(s1):
    cands = np.unique(np.quantile(s1, 1 - np.logspace(0, -2.3, 40))); out = {}
    for tg in TARGETS:
        out[tg] = float(cands[-1])
        for t in cands:
            pas = persist(s1 >= t, SS1, WW1)
            if fa_of(evalcounts("x", SS1[pas], WW1[pas], o1, e1, step1, pid1, False)) <= tg: out[tg] = float(t); break
    return out
tN, tV = pick(sN), pick(sV); stored = json.load(open("results/final_thresholds.json")); st = {float(k): v for k, v in stored["thresholds"]["cascade"].items()}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
jn, jv = json.load(open(OUT + "filter_retrained.json")), json.load(open("results/timefix/e28_filter_V2.json"))
tr = lambda j: json.dumps(j["learner"]["gradient_booster"]["model"]["trees"], sort_keys=True)
res = dict(THR_S_recomputed=THR_S, THR_S_stored=stored["THR_S"], THR_S_equal=THR_S == stored["THR_S"], filt_recall_recomputed=rc[j], filt_recall_stored=stored["filt_recall"],
           sha256_retrained=sha(OUT + "filter_retrained.json"), sha256_V2=sha("results/timefix/e28_filter_V2.json"), file_hash_equal=sha(OUT + "filter_retrained.json") == sha("results/timefix/e28_filter_V2.json"),
           trees_identical=tr(jn) == tr(jv), n_dev1_screened_rows=int(len(sN)), dev1_score_max_abs_diff=float(np.abs(sN - sV).max()), dev1_scores_identical=bool(np.array_equal(sN, sV)),
           thresholds_stored={str(k): v for k, v in st.items()}, thresholds_retrained={str(k): v for k, v in tN.items()}, thresholds_V2={str(k): v for k, v in tV.items()},
           retrained_matches_stored=all(abs(tN[k] - st[k]) < 1e-9 for k in TARGETS), V2_matches_stored=all(abs(tV[k] - st[k]) < 1e-9 for k in TARGETS))
json.dump(res, open(OUT + "filter_check.json", "w"), indent=1); log(json.dumps(res, indent=1))
