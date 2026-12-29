"""E28: improving recall at LOW false alarms (target <= 0.2 per patient-day) with a screener + stage-2 filter, under a FRESH-DATA protocol.
No person group is used to choose anything twice (rule of 2026-12-21):
  FILT  = train-role persons NOT used to train stage 1 (group 1 of the train permutation), inj seeds 110/111: trains the screener threshold and the filters
          (stage-1 scores on these persons are out of sample, unlike E27 where the filter was trained on stage-1's own training persons).
  DEV1  = validation-role persons group 1 (disjoint from the original validation persons), inj seed 300: chooses ONE design among the pre-declared variants and sets the thresholds.
  DEV2  = validation-role persons group 2, inj seed 301: confirmation of the locked design, evaluated ONCE with the thresholds fixed on DEV1.
  Original validation persons (group 0) and test persons are not loaded. Every variant is logged to results/variant_log_all.csv.
Stage 1 = the clock-free retrain (results/timefix/stage1_noclock.*, seed 0). Variants (pre-declared):
  V0 E27 feature set; V1 = V0 + score history features (max/mean of the stage-1 score over the last 30/60/180 min, rule flags in the last 60 min);
  V2 = V1 + patient-adaptive score features (score minus the person's past-only 24-h median, past-only 24-h 90th percentile of the score);
  V1p, V2p = V1/V2 with a persistence rule (an alarm needs the filter to pass on two consecutive valid readings).
Usage: e28_improve.py design   -> builds data, trains filters, evaluates variants on DEV1, writes results/e28_dev1_*.csv and locks results/e28_locked.json
       e28_improve.py confirm  -> evaluates the locked design on DEV2 once (refuses to run twice)."""
import sys, json, time, os
sys.path.insert(0, ".")
import os; os.environ.setdefault("STAGE1_CLOCK", "on")      # these exploratory scripts index the 29-column layout (clock columns present)
import numpy as np, pandas as pd, torch, xgboost as xgb
from multiprocessing import Pool
from scipy.stats import chi2
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, stage2 as S2, baselines as BL
MODE = sys.argv[1]; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
TAG = "noclock"; WIN_MIN = 720; RULES = ["r_frozen", "r_range", "r_rate", "r_pisa"]; CLOCK = ["hour_sin", "hour_cos"]
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
MC = json.load(open(f"results/timefix/stage1_{TAG}.json")); mu, sd = np.array(MC["mu"]), np.array(MC["sd"]); ALLC = MC["all_cols"]; IDX = [ALLC.index(c) for c in MC["cols"]]
net = M.TinyMLP(len(IDX), 1); net.load_state_dict(torch.load(f"results/timefix/stage1_{TAG}.pt")["0"]); net.eval()
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick, grp): return ES.load_series(ES.pick_persons_group(a, SP, role, n, pick, grp), a, SP, role, PR.MAX_DAYS)
def kal_score(z, step, window_min=60):
    w = max(1, int(round(window_min / step))); s = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)).rolling(w, min_periods=1).sum().to_numpy()
    n = pd.Series((~np.isnan(z)).astype(float)).rolling(w, min_periods=1).sum().to_numpy().astype(int); out = np.full(len(z), np.nan); ok = n > 0
    out[ok] = -chi2.logsf(s[ok], n[ok]); return np.minimum(out, 1e4)
def rel_feats(s, step):
    g = pd.Series(s.glucose_obs.to_numpy(float)); w = 1440 // step; past = g.shift(1); r = past.rolling(w, min_periods=max(4, w // 4))
    med, q1, q3 = r.median(), r.quantile(0.25), r.quantile(0.75); iqr = (q3 - q1).clip(lower=5.0); k = max(2, 60 // step); m = g.rolling(k, min_periods=1)
    return np.stack([((g - med) / iqr), ((m.mean() - med) / iqr), ((m.min() - med) / iqr), ((m.max() - med) / iqr), med, iqr], 1).astype(np.float32)
def ctx_feats(p, rule, valid, step):
    pm = pd.Series(np.where(valid, p, np.nan)); k = lambda m: max(1, m // step); w = 1440 // step
    c = [pm.rolling(k(30), min_periods=1).max(), pm.rolling(k(60), min_periods=1).max(), pm.rolling(k(60), min_periods=1).mean(), pm.rolling(k(180), min_periods=1).max(),
         pd.Series(rule.astype(float)).rolling(k(60), min_periods=1).sum()]
    past = pm.shift(1).rolling(w, min_periods=max(4, w // 4)); med, q90 = past.median(), past.quantile(0.9)
    return np.stack(c + [med, pm - med, q90], 1).astype(np.float32)
CTX = ["p_max30", "p_max60", "p_mean60", "p_max180", "rule_cnt60", "p_med24", "p_dev24", "p_q90_24"]
COLS29 = F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS; REL = ["rel_g", "rel_mean60", "rel_min60", "rel_max60", "med24", "iqr24"]
WN = S2.features(np.zeros((2, S2.n_win(5, WIN_MIN)), np.float32) + 100, 5).shape[1]; COLNAMES = COLS29 + ["p_stage1"] + [f"w{i}" for i in range(WN)] + REL + ["step_norm"] + CTX
def per_series(outs, evs):
    feats = F.build_features(outs, kf, lim); fcs = Fc.features(outs, nets); res = []
    for s, f, c, ev in zip(outs, feats, fcs, evs):
        step = int(s.sampling_min.iloc[0]); fr = pd.concat([f, c], axis=1); X = fr[COLS29].to_numpy(np.float64)
        Xs = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -6, 6).astype(np.float32)[:, IDX]
        with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(Xs)).squeeze(1)).numpy()
        valid = ~np.isnan(s.glucose_obs.to_numpy(float)); ts = s.timestamp.to_numpy(); pos = np.zeros(len(s), bool); drift = np.zeros(len(s), bool)
        for e in ev.itertuples():
            a0, a1 = E.attribution_window(e); m = (ts >= a0) & (ts <= a1)
            if e.type == "drift": drift |= m
            else: pos |= m
        rule = fr[RULES].to_numpy().max(1) > 0
        res.append(dict(step=step, X=X.astype(np.float32), p=p, rule=rule, valid=valid, pos=pos, drift=drift, kal=kal_score(f.k_z.to_numpy(float), step), z=f.k_z.to_numpy(float),
                        rel=rel_feats(s, step), ctx=ctx_feats(p, rule, valid, step)))
    return res
def rows_matrix(outs, R, sel):
    X, ser, row = [], [], []
    for i, (s, r) in enumerate(zip(outs, R)):
        idx = sel[i]
        if len(idx) == 0: continue
        st = r["step"]; W, _, _ = S2.series_windows(s, st, WIN_MIN); wf = S2.features(W[idx], st)
        X.append(np.concatenate([r["X"][idx], r["p"][idx, None], wf, r["rel"][idx], np.full((len(idx), 1), st / 15.0, np.float32), r["ctx"][idx]], 1)); ser.append(np.full(len(idx), i)); row.append(idx)
    return np.concatenate(X), np.concatenate(ser), np.concatenate(row)
def make_set(role, per_src, pick, grp, seeds):
    ser = load(role, per_src, pick, grp); out = []
    for sd_ in seeds:
        o, e = ES.inject_all(ser, sd_); out.append((o, e, per_series(o, e)))
    log(role, "group", grp, "series", len(ser), "seeds", seeds, "persons", len({str(s.patient_id.iloc[0]) for s in ser})); return out
FEATS = {"V0": [c for c in COLNAMES if c not in CLOCK + CTX], "V1": [c for c in COLNAMES if c not in CLOCK + CTX[5:]], "V2": [c for c in COLNAMES if c not in CLOCK]}
CI = {k: [COLNAMES.index(c) for c in v] for k, v in FEATS.items()}
VARS = {"V0": ("V0", False), "V1": ("V1", False), "V2": ("V2", False), "V1p": ("V1", True), "V2p": ("V2", True)}
def persist(passed, ser, row):
    """alarm only where the previous row of the same series also passed (rows are sorted by series then row; consecutive means row-1 passed)."""
    out = np.zeros(len(passed), bool); key = set(zip(ser[passed].tolist(), row[passed].tolist()))
    for k in np.flatnonzero(passed):
        if (int(ser[k]), int(row[k]) - 1) in key: out[k] = True
    return out
FILT = make_set("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1, (110, 111)) if MODE == "design" else None
def chosen_set(): return make_set("val", 8, PR.VAL_PICK_SEED, 1, (300,)) if MODE == "design" else make_set("val", 8, PR.VAL_PICK_SEED, 2, (301,))
EV = chosen_set()
# ---- screener threshold (design only): stage-1 score threshold giving event recall ~0.55 on FILT persons
def evalcounts(args):
    name, g, ser, row, o, e, step_, pid_ = args
    rows = []
    for i, (s, ev) in enumerate(zip(o, e)):
        al = np.zeros(len(s), bool); al[row[ser == i]] = True; r = E.evaluate_series(s, ev, al); base = dict(model=name, rate=int(step_[i]), g=g, pid=pid_[i])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    return rows
def run_tasks(tasks): 
    global _T; _T = tasks
    with Pool(8) as pool: out = pool.map(_work, range(len(tasks)), chunksize=1)
    return pd.DataFrame([r for o in out for r in o])
def _work(i): return evalcounts(_T[i])
def curve_from(C, model, rate=None):
    c = C[(C.model == model) & ((C.rate == rate) if rate else True)]; gs = sorted(c.g.unique()); fa, rec = [], []
    for g in gs:
        x = c[c.g == g]; f = x[x.type == "__fa__"]; days = f.days.sum(); fa.append((f.n_eps.sum() - f.true_eps.sum()) / max(days, 1)); e = x[x.type != "__fa__"]; rec.append(e.n_det.sum() / max(e.n_events.sum(), 1))
    fa, rec = np.array(fa), np.array(rec); o = np.argsort(fa, kind="stable"); return fa[o], rec[o]
def at(fa, rec, x): return float(np.interp(x, fa, rec)) if fa.min() <= x <= fa.max() else float("nan")
if MODE == "design":
    ps = [r for (o, e, R) in FILT for r in R]; outs = [s for (o, e, R) in FILT for s in o]; evs = [x for (o, e, R) in FILT for x in e]
    pall = np.concatenate([r["p"][r["valid"]] for r in ps]); GRID = np.quantile(pall, 1 - np.logspace(np.log10(0.30), np.log10(0.002), 30))
    def f_eval(t): return E.summarise(outs, evs, [(r["p"] >= t) & r["valid"] for r in ps])["flat"]["event_recall"]
    with Pool(8) as pool: rc = pool.map(f_eval, list(GRID))
    j = int(np.argmin(np.abs(np.array(rc) - 0.55))); THR_S = float(GRID[j]); log("screener threshold", THR_S, "FILT recall", rc[j])
    # ---- train filters on FILT rows flagged by the screener
    XT, YT, ST, RT = [], [], [], []
    for (o, e, R) in FILT:
        sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"] & ~r["drift"]) for r in R]; X, ser, row = rows_matrix(o, R, sel); XT.append(X); YT.append(np.concatenate([R[i]["pos"][sel[i]] for i in range(len(R)) if len(sel[i])]))
    XT = np.concatenate(XT); YT = np.concatenate(YT); log("filter training rows", len(XT), "pos", float(YT.mean()))
    models = {}
    for v in ("V0", "V1", "V2"):
        m = xgb.XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss", verbosity=0)
        m.fit(XT[:, CI[v]], YT); models[v] = m; m.save_model(f"results/timefix/e28_filter_{v}.json")
    json.dump(dict(THR_S=THR_S, filt_recall=rc[j]), open("results/e28_screener.json", "w"))
else:
    if os.path.exists("results/e28_confirm_done.txt"): sys.exit("DEV2 confirmation already run once: not repeated")
    THR_S = json.load(open("results/e28_screener.json"))["THR_S"]; locked = json.load(open("results/e28_locked.json")); models = {}
    for v in FEATS: 
        if os.path.exists(f"results/timefix/e28_filter_{v}.json"): m = xgb.XGBClassifier(); m.load_model(f"results/timefix/e28_filter_{v}.json"); models[v] = m
(o, e, R), = EV; step_ = [r["step"] for r in R]; pid_ = [str(s.patient_id.iloc[0]) for s in o]; off = np.r_[0, np.cumsum([len(r["p"]) for r in R])]
sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R]; X, SER, ROW = rows_matrix(o, R, sel)
TASKS = []; META = []; THV = {}
GRIDF = np.r_[-1.0, 1 - np.logspace(0, -2, 24)[1:]]
for vn, (fv, pers) in (VARS.items() if MODE == "design" else []):
    if vn not in models and fv not in models: continue
    s = models[fv].predict_proba(X[:, CI[fv]])[:, 1]; qs = np.r_[-1.0, np.quantile(s, 1 - np.logspace(0, -2, 24)[1:])]
    THV[f"cascade__{vn}"] = qs
    for g, t in enumerate(qs):
        pas = s >= t; pas = persist(pas, SER, ROW) if pers else pas; TASKS.append((f"cascade__{vn}", g, SER[pas], ROW[pas], o, e, step_, pid_))
    META.append(dict(variant=vn, n_flagged=len(s)))
valid = valid_ = np.concatenate([r["valid"] for r in R]); P = P_ = np.concatenate([r["p"] for r in R]); K = K_ = np.concatenate([r["kal"] for r in R])
for name, v in (("stage1_alone", P), ("kalman_chi2", K)) if MODE == "design" else []:
    tg_ = np.quantile(v[valid & ~np.isnan(v)], 1 - np.logspace(np.log10(0.2), np.log10(0.0003), 30)); THV[name] = tg_
    for g, t in enumerate(tg_):
        hit = np.flatnonzero(valid & (v >= t)); ser = np.searchsorted(off, hit, side="right") - 1; TASKS.append((name, g, ser, hit - off[ser], o, e, step_, pid_))
if MODE == "confirm":
    TASKS = []; best = locked["design"]; fv, pers = VARS[best]; s_ = models[fv].predict_proba(X[:, CI[fv]])[:, 1]
    for tg in (0.2, 0.1):
        t = locked["threshold_index"][f"cascade__{best}@{tg}"]["value"]; pas = s_ >= t; pas = persist(pas, SER, ROW) if pers else pas; TASKS.append((f"cascade__{best}@{tg}", 0, SER[pas], ROW[pas], o, e, step_, pid_))
        for name, v in (("stage1_alone", P_), ("kalman_chi2", K_)):
            tv = locked["threshold_index"][f"{name}@{tg}"]["value"]; hit = np.flatnonzero(valid_ & (v >= tv)); ser = np.searchsorted(off, hit, side="right") - 1; TASKS.append((f"{name}@{tg}", 0, ser, hit - off[ser], o, e, step_, pid_))
C = run_tasks(TASKS); C.to_csv(f"results/e28_{MODE}_counts.csv.gz", index=False); log("evaluated", len(TASKS), "tasks")
# ---- summary: recall at FA 0.1 / 0.2 / 0.3 per variant and rate (curve), patient bootstrap handled in the summary script
if MODE == "design":
    rows = []
    for m in C.model.unique():
        for rate in (None, 5, 15):
            fa, rec = curve_from(C, m, rate); rows.append(dict(model=m, rate=rate or "all", **{f"recall_at_fa_{x}": at(fa, rec, x) for x in (0.1, 0.2, 0.3, 0.5)}, max_fa=float(fa.max())))
    D = pd.DataFrame(rows); D.to_csv("results/e28_design_dev1.csv", index=False); print(D.round(3).to_string(index=False))
    cand = D[(D.rate == "all") & D.model.str.startswith("cascade")].sort_values("recall_at_fa_0.2", ascending=False)
    best = cand.iloc[0].model.replace("cascade__", ""); log("LOCKED design (best recall at 0.2 FA on DEV1):", best)
    # thresholds on DEV1 at FA 0.2 and 0.1 for the locked design and for stage 1 alone (lowest score threshold with FA <= target)
    thrs = {}
    for mname, vn in ((f"cascade__{best}", best), ("stage1_alone", None), ("kalman_chi2", None)):
        for tg in (0.2, 0.1):
            c = C[C.model == mname]; best_g = None
            for g in sorted(c.g.unique()):
                x = c[c.g == g]; f = x[x.type == "__fa__"]; fa_ = (f.n_eps.sum() - f.true_eps.sum()) / max(f.days.sum(), 1)
                if fa_ <= tg: best_g = int(g); break
            thrs[f"{mname}@{tg}"] = dict(index=best_g, value=(None if best_g is None else float(THV[mname][best_g])))
    V = pd.DataFrame([dict(experiment="E28", variant=r.model, eval_set="DEV1 (val-role group 1, inj seed 300)", date="2026-12-21", recall_at_fa_0_2=r["recall_at_fa_0.2"], recall_at_fa_0_1=r["recall_at_fa_0.1"]) for _, r in D[D.rate == "all"].iterrows()])
    V.to_csv("results/variant_log_all.csv", mode="a", header=not os.path.exists("results/variant_log_all.csv"), index=False)
    json.dump(dict(design=best, threshold_index=thrs, variants_tried=len(models) + 2), open("results/e28_locked.json", "w"), indent=1)

if MODE == "confirm":
    from src import protocol as PR2
    rng = np.random.default_rng(PR.BOOT_SEED); out = []
    pids = np.array(sorted(set(pid_))); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    def counts(model):
        c = C[C.model == model]; ev = c[c.type != "__fa__"]; f = c[c.type == "__fa__"]
        n = ev.groupby("pid").n_events.sum().reindex(pids).fillna(0).to_numpy(); k = ev.groupby("pid").n_det.sum().reindex(pids).fillna(0).to_numpy()
        e_ = (f.n_eps - f.true_eps).groupby(f.pid).sum().reindex(pids).fillna(0).to_numpy(); d = f.groupby("pid").days.sum().reindex(pids).fillna(0).to_numpy(); return n, k, e_, d
    ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5)); best = locked["design"]
    for tg in (0.2, 0.1):
        res = {}
        for lab, m in (("cascade", f"cascade__{best}@{tg}"), ("stage1_alone", f"stage1_alone@{tg}"), ("kalman_chi2", f"kalman_chi2@{tg}")):
            n, k, e_, d = counts(m); res[lab] = ((k.sum() / n.sum(), e_.sum() / d.sum()), (W @ k) / np.maximum(W @ n, 1), (W @ e_) / np.maximum(W @ d, 1e-9))
            out.append(dict(target_fa_set_on_dev1=tg, model=lab, design=best if lab == "cascade" else "", recall=res[lab][0][0], recall_lo=ci(res[lab][1])[0], recall_hi=ci(res[lab][1])[1], fa_per_day=res[lab][0][1], fa_lo=ci(res[lab][2])[0], fa_hi=ci(res[lab][2])[1], n_events=int(n.sum()), n_persons=len(pids)))
        for ref in ("stage1_alone", "kalman_chi2"):
            d_ = res["cascade"][1] - res[ref][1]; out.append(dict(target_fa_set_on_dev1=tg, model=f"cascade minus {ref}", recall=res["cascade"][0][0] - res[ref][0][0], recall_lo=ci(d_)[0], recall_hi=ci(d_)[1]))
    D = pd.DataFrame(out); D.to_csv("results/e28_confirm_dev2.csv", index=False); print(D.round(3).to_string(index=False))
    pd.DataFrame([dict(experiment="E28", variant=f"cascade__{best} (locked)", eval_set="DEV2 (val-role group 2, inj seed 301), single run", date="2026-12-21", recall_at_fa_0_2=float(D[(D.target_fa_set_on_dev1 == 0.2) & (D.model == "cascade")].recall.iloc[0]), recall_at_fa_0_1=float(D[(D.target_fa_set_on_dev1 == 0.1) & (D.model == "cascade")].recall.iloc[0]))]).to_csv("results/variant_log_all.csv", mode="a", header=False, index=False)
    open("results/e28_confirm_done.txt", "w").write("confirmation run on DEV2 done once; do not rerun to tune\n")
