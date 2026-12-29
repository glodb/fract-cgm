"""E30: autoencoder baselines, validation persons only. Trains the small (~1.6k params) and large (~9.4k) dense autoencoders on CLEAN windows of FILT persons (training-role group 1, no injected events),
early stopping on clean windows of the original validation persons, sets thresholds on DEV1 (validation-role group 1, inj seed 300) at 0.1, 0.2, 0.3, 0.5 false alarms per day (lowest threshold with FA <= target; no timeout),
and writes DEV1 recall-vs-false-alarm curves next to stage 1, the E28 cascade, Kalman + chi-square and CUSUM. Stage 1 and the cascade here are the validated clock-free STAND-INS (timefix model); the test pass retrains stage 1 by
scripts/run_stage1.py. Artifacts: results/e30/ae_{small,large}.pt, results/e30/ae_thresholds.json (LOCKED), results/e30_dev1_curves.csv, results/e30_dev1_type_recall.csv. No test persons."""
import sys, json, time, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, xgboost as xgb
from multiprocessing import Pool
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, baselines as B
from src.autoenc import AE
from src.cascade import Pipe, persist
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT; TARGETS = (0.1, 0.2, 0.3, 0.5)
def load(role, n, pick, grp): return ES.load_series(ES.pick_persons_group(a, SP, role, n, pick, grp), a, SP, role, PR.MAX_DAYS)
train_clean = load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1); val_clean = load("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED, 0)
AES = {k: AE(k, 0).fit(train_clean, val_clean) for k in ("small", "large")}
for k, m in AES.items(): m.save(f"results/e30/ae_{k}.pt"); log(k, m.info)
# ---- DEV1
ser1 = load("val", 8, PR.VAL_PICK_SEED, 1); o1, e1 = ES.inject_all(ser1, 300); step_ = [int(s.sampling_min.iloc[0]) for s in o1]; pid_ = [str(s.patient_id.iloc[0]) for s in o1]
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
MC = json.load(open("results/timefix/stage1_noclock.json")); IDX = [MC["all_cols"].index(c) for c in MC["cols"]]; net = M.TinyMLP(len(IDX), 1); net.load_state_dict(torch.load("results/timefix/stage1_noclock.pt")["0"]); net.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
PIPE = Pipe(MC["cols"], np.array(MC["mu"])[IDX], np.array(MC["sd"])[IDX], net, kf, lim, nets); R = PIPE.per_series(o1, e1); feats = F.build_features(o1, kf, lim)
off = np.r_[0, np.cumsum([len(r["p"]) for r in R])]; V = np.concatenate([r["valid"] for r in R]); SC = {"stage1_alone": np.concatenate([r["p"] for r in R]), "kalman_chi2": np.concatenate([r["kal"] for r in R]),
      "ae_small": np.concatenate([AES["small"].score(s) for s in o1]), "ae_large": np.concatenate([AES["large"].score(s) for s in o1])}
Z = [f.k_z.to_numpy(float) for f in feats]
def vec(v):
    def f(t): hit = np.flatnonzero(V & (v >= t) & ~np.isnan(v)); ser = np.searchsorted(off, hit, side="right") - 1; return ser, hit - off[ser]
    return f
def cusum(h): ser, row = zip(*[(np.full(len(r_), i), r_) for i, r_ in ((i, np.flatnonzero(B.cusum(z, 0.5, h))) for i, z in enumerate(Z))]); return np.concatenate(ser).astype(int), np.concatenate(row).astype(int)
sel = [np.flatnonzero((r["p"] >= json.load(open("results/e28_screener.json"))["THR_S"]) & r["valid"]) for r in R]; X, SS, WW = PIPE.rows_matrix(o1, R, sel); flt = xgb.XGBClassifier(); flt.load_model("results/timefix/e28_filter_V2.json"); sc_ = flt.predict_proba(X)[:, 1]
TASKS = []; TH = {}
for name, v in SC.items():
    grid = np.unique(np.quantile(v[V & ~np.isnan(v)], 1 - np.logspace(np.log10(0.2), np.log10(0.0003), 36))); TH[name] = grid
    for g, t in enumerate(grid): TASKS.append((name, g, *vec(v)(t)))
TH["cascade"] = np.unique(np.quantile(sc_, 1 - np.logspace(0, -2.3, 40)))
for g, t in enumerate(TH["cascade"]): pas = persist(sc_ >= t, SS, WW); TASKS.append(("cascade", g, SS[pas], WW[pas]))
TH["cusum"] = np.array([1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40.0])
for g, h in enumerate(TH["cusum"]): TASKS.append(("cusum", g, *cusum(h)))
E.TIMEOUT_MIN.clear()
def work(i):
    name, g, ser, row = TASKS[i]; rows = []
    for k, (s, ev) in enumerate(zip(o1, e1)):
        al = np.zeros(len(s), bool); al[row[ser == k]] = True; r = E.evaluate_series(s, ev, al); base = dict(model=name, rate=step_[k], g=g, pid=pid_[k])
        rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
        if len(r["events"]):
            for typ, gg in r["events"].groupby("type"): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    return rows
with Pool(8) as pool: out = pool.map(work, range(len(TASKS)), chunksize=1)
C = pd.DataFrame([r for x in out for r in x]); C.to_csv("results/e30_dev1_counts.csv.gz", index=False); log("evaluated", len(TASKS))
def curve(c, types=None):
    fa, rec, gs = [], [], sorted(c.g.unique())
    for g in gs:
        x = c[c.g == g]; f = x[x.type == "__fa__"]; fa.append((f.n_eps.sum() - f.true_eps.sum()) / max(f.days.sum(), 1)); ev = x[x.type != "__fa__"]
        if types: ev = ev[ev.type.isin(types)]
        rec.append(ev.n_det.sum() / max(ev.n_events.sum(), 1))
    return np.array(fa), np.array(rec), gs
at = lambda fa, rec, x: float(np.interp(x, np.sort(fa), rec[np.argsort(fa, kind="stable")])) if fa.min() <= x <= fa.max() else float("nan")
rows, th_out, trows = [], {}, []
types = sorted(C[C.type != "__fa__"].type.unique())
for m in C.model.unique():
    c = C[C.model == m]; fa, rec, gs = curve(c)
    r = dict(model=m, **{f"recall_at_fa_{x}": at(fa, rec, x) for x in TARGETS}); rows.append(r)
    for t in types: trows.append(dict(model=m, type=t, **{f"recall_at_fa_{x}": at(*curve(c, {t})[:2], x) for x in (0.2, 0.5)}))
    if m.startswith("ae_"):
        th_out[m] = {}
        for tg in TARGETS:
            th_out[m][str(tg)] = float(TH[m][next((gi for gi, f_ in zip(gs, fa) if f_ <= tg), gs[-1])])
        nparam = {st: AES[m.split("_")[1]].info[st]["params"] for st in (5, 15)}; th_out[m]["params"] = nparam
pd.DataFrame(rows).to_csv("results/e30_dev1_curves.csv", index=False); pd.DataFrame(trows).to_csv("results/e30_dev1_type_recall.csv", index=False); json.dump(th_out, open("results/e30/ae_thresholds.json", "w"), indent=1)
pd.set_option("display.width", 250); print(pd.DataFrame(rows).round(3).to_string(index=False)); T = pd.DataFrame(trows).pivot_table(index="type", columns="model", values="recall_at_fa_0.2"); print(T.round(2).to_string())
pd.DataFrame([dict(experiment="E30", variant=r["model"], eval_set="DEV1 (val-role group 1, inj seed 300)", date="2026-12-21", recall_at_fa_0_2=r["recall_at_fa_0.2"], recall_at_fa_0_1=r["recall_at_fa_0.1"]) for r in rows if r["model"].startswith("ae_")]).to_csv("results/variant_log_all.csv", mode="a", header=False, index=False)
