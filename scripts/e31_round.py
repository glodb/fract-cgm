"""E31: raise overall recall and cover more attack types. ROW-LEVEL detector (no screener cap): XGBoost scoring every valid reading from stage-1 inputs, the stage-1 score,
12-h window features, patient-relative features, score history and NEW relative features aimed at the missed types (replay match against the past 24 h, same-time-yesterday
residuals, position inside the recent range, low-glucose floor features; src/cascade.EXTRA). Clock-free, causal.
Fresh-data protocol: TRAINX = training-role persons group 1 (stage 1 never saw them; inj seeds 110/111); DEV group of THIS round = training-role group given as argv[2], inj seed argv[3].
Each round uses a NEW group and chooses once. Pre-declared variants of round A: G0 (stage-1 inputs + score), G1 (+ window/relative/history), G2 (+ EXTRA), G2d6 (G2, depth 6); each with and without persistence (two consecutive readings).
Usage: e31_round.py A 2 400  -> results/e31_A_*.csv.  Test persons and the original validation persons are not loaded."""
import sys, json, time, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, xgboost as xgb
os.environ.setdefault("STAGE1_CLOCK", "on")
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E
from src.cascade import Pipe, persist, EXTRA, CTX, REL
RND, GRP, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
MC = json.load(open("results/timefix/stage1_noclock.json")); IDX = [MC["all_cols"].index(c) for c in MC["cols"]]
net = M.TinyMLP(len(IDX), 1); net.load_state_dict(torch.load("results/timefix/stage1_noclock.pt")["0"]); net.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
PIPE = Pipe(MC["cols"], np.array(MC["mu"])[IDX], np.array(MC["sd"])[IDX], net, kf, lim, nets, extra=True); NAMES = PIPE.names
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(grp): return ES.load_series(ES.pick_persons_group(a, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, grp), a, SP, "train", PR.MAX_DAYS)
rng = np.random.default_rng(0)
# ---- TRAINX
XT, YT = [], []
for sd_ in (110, 111):
    ser = load(1); o, e = ES.inject_all(ser, sd_); R = PIPE.per_series(o, e)
    sel = []
    for r in R:
        base = r["valid"] & ~r["drift"]; keep = base & (r["pos"] | (rng.random(len(base)) < 0.2)); sel.append(np.flatnonzero(keep))
    X, ser_, row = PIPE.rows_matrix(o, R, sel); XT.append(X); YT.append(np.concatenate([R[i]["pos"][sel[i]] for i in range(len(R)) if len(sel[i])])); log("TRAINX seed", sd_, X.shape)
XT = np.concatenate(XT); YT = np.concatenate(YT); log("train rows", XT.shape, "pos", float(YT.mean()))
GROUPS = {"G0": NAMES[:len(MC["cols"]) + 1], "G1": [c for c in NAMES if c not in EXTRA], "G2": NAMES}
CI = {k: [NAMES.index(c) for c in v] for k, v in GROUPS.items()}
VARS = {"G0": ("G0", 4), "G1": ("G1", 4), "G2": ("G2", 4), "G2d6": ("G2", 6)}; MODELS = {}
for vn, (g, d) in VARS.items():
    m = xgb.XGBClassifier(n_estimators=500, max_depth=d, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss", verbosity=0)
    m.fit(XT[:, CI[g]], YT); MODELS[vn] = m; log("trained", vn)
del XT
# ---- DEV round group
ser = load(GRP); o, e = ES.inject_all(ser, SEED); R = PIPE.per_series(o, e); step_ = [r["step"] for r in R]; pid_ = [str(s.patient_id.iloc[0]) for s in o]
log("DEV series", len(o), "persons", len(set(pid_)))
sel = [np.flatnonzero(r["valid"]) for r in R]; X, SER, ROW = PIPE.rows_matrix(o, R, sel); off = np.r_[0, np.cumsum([len(r["p"]) for r in R])]
V = np.concatenate([r["valid"] for r in R]); P = np.concatenate([r["p"] for r in R]); K = np.concatenate([r["kal"] for r in R]); TASKS = []
EXC = np.logspace(np.log10(0.05), np.log10(0.0003), 36)
for vn, (g, d) in VARS.items():
    s = MODELS[vn].predict_proba(X[:, CI[g]])[:, 1]
    for pers in (False, True):
        for gi, t in enumerate(np.quantile(s, 1 - EXC)):
            pas = s >= t; pas = persist(pas, SER, ROW) if pers else pas; TASKS.append((f"{vn}{'p' if pers else ''}", gi, SER[pas], ROW[pas]))
for name, v in (("stage1_alone", P), ("kalman_chi2", K)):
    for gi, t in enumerate(np.quantile(v[V & ~np.isnan(v)], 1 - EXC)):
        hit = np.flatnonzero(V & (v >= t)); ser_ = np.searchsorted(off, hit, side="right") - 1; TASKS.append((name, gi, ser_, hit - off[ser_]))
def work(i):
    name, g, ser_, row = TASKS[i]; rows = []
    for k, (s, ev) in enumerate(zip(o, e)):
        al = np.zeros(len(s), bool); al[row[ser_ == k]] = True; r = E.evaluate_series(s, ev, al); base = dict(model=name, rate=step_[k], g=g, pid=pid_[k])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    return rows
with Pool(8) as pool: out = pool.map(work, range(len(TASKS)), chunksize=1)
C = pd.DataFrame([r for x in out for r in x]); C.to_csv(f"results/e31_{RND}_counts.csv.gz", index=False); log("evaluated", len(TASKS))
def curve(c, types=None):
    fa, rec = [], []
    for g in sorted(c.g.unique()):
        x = c[c.g == g]; f = x[x.type == "__fa__"]; fa.append((f.n_eps.sum() - f.true_eps.sum()) / max(f.days.sum(), 1)); ev = x[x.type != "__fa__"]
        if types is not None: ev = ev[ev.type.isin(types)]
        rec.append(ev.n_det.sum() / max(ev.n_events.sum(), 1))
    fa, rec = np.array(fa), np.array(rec); o_ = np.argsort(fa, kind="stable"); return fa[o_], rec[o_]
at = lambda fa, rec, x: float(np.interp(x, fa, rec)) if fa.min() <= x <= fa.max() else float("nan")
types = sorted(C[C.type != "__fa__"].type.unique()); rows = []
for m in C.model.unique():
    for rate in ("all", 5, 15):
        c = C[C.model == m] if rate == "all" else C[(C.model == m) & (C.rate == rate)]
        r = dict(model=m, rate=rate)
        for x in (0.1, 0.2, 0.3, 0.5): r[f"recall_at_fa_{x}"] = at(*curve(c), x)
        if rate == "all":
            for t in types: r[f"type_{t}_at_0.2"] = at(*curve(c, {t}), 0.2)
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(f"results/e31_{RND}_summary.csv", index=False); pd.set_option("display.width", 250)
print(D[D.rate == "all"][["model", "recall_at_fa_0.1", "recall_at_fa_0.2", "recall_at_fa_0.3", "recall_at_fa_0.5"]].round(3).to_string(index=False))
print(D[D.rate == "all"].set_index("model")[[c for c in D.columns if c.startswith("type_")]].round(2).T.to_string())
V_ = D[D.rate == "all"]; pd.DataFrame([dict(experiment=f"E31 round {RND}", variant=r.model, eval_set=f"train-role group {GRP}, inj seed {SEED}", date="2026-12-21", recall_at_fa_0_2=r["recall_at_fa_0.2"], recall_at_fa_0_1=r["recall_at_fa_0.1"]) for _, r in V_.iterrows()]).to_csv("results/variant_log_all.csv", mode="a", header=not os.path.exists("results/variant_log_all.csv"), index=False)
