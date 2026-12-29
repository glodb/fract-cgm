"""Baselines at MATCHED false alarms: Kalman+chi-square, CUSUM and Isolation Forest each get their alarm threshold tuned so the
pooled false alarms per patient-day equal 0.3 and 0.5 (same procedure as run_matched.py / run_matched_cv.py for stage 1), then
recall (60-min rule) is compared with deployed stage 1 and with stage 1 without forecaster, patient-level paired bootstrap.
Also reports each baseline at its DEFAULT setting (the one used in run_baselines.py) in the same framework.

Tuned parameter: Kalman+chi2 -> significance level (score = -log survival function of the windowed chi-square statistic;
the default p=0.999 is score 6.908); CUSUM -> decision limit h (default 5, reference k=0.5 fixed); IForest -> score threshold
(default = 99.5th percentile of clean training scores). Kalman (q, r) and IForest are fitted on training persons only.
Like run_matched.py, thresholds are set on TEST scores (a curve comparison, not a deployable rule); threshold fixed inside bootstrap.

Usage: python scripts/run_baselines_matched.py        # single split (same 97 test series as run_matched.py)
       python scripts/run_baselines_matched.py cv     # 5-fold CV incl. ds15 (needs results of scripts/run_stage1.py 0..4)"""
import sys
sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import chi2
from src import evalset as ES, evaluate as E, protocol as PR, cvsets as CV, baselines as B

CVMODE = len(sys.argv) > 1 and sys.argv[1] == "cv"
import os
FIX = os.environ.get("FIXED_THRESHOLDS")           # path of a thresholds csv from an earlier run: reuse those thresholds instead of matching again
OUT = ("results/cv/baseline_matched_" if CVMODE else "results/baseline_matched_") + ("timeout_" if os.environ.get("DEVICE_TIMEOUT") == "on" else "")
TARGETS = (0.3, 0.5)
BASELINES = ("kalman_chi2", "cusum", "iforest")
S1 = {"stage1": "cutoff_p", "stage1_base": "abl_no_forecaster_p"}
DEF = {"kalman_chi2": float(-np.log(1 - 0.999)), "cusum": 5.0}   # defaults of run_baselines.py: chi-square p = 0.999 (score = -log(1-p)), CUSUM h = 5
a = pd.read_parquet("data/splits/assignments.parquet")

def kal_score(z, step, window_min=60):
    w = max(1, int(round(window_min / step)))
    s = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)).rolling(w, min_periods=1).sum().to_numpy()
    n = pd.Series((~np.isnan(z)).astype(float)).rolling(w, min_periods=1).sum().to_numpy().astype(int)
    out = np.full(len(z), np.nan); ok = n > 0
    out[ok] = -chi2.logsf(s[ok], n[ok]); return np.minimum(out, 1e4)

def cusum_batch(Zs, h, k=0.5):
    """Two-sided CUSUM with restart after each alarm, run on many series at once (rows of a NaN-padded matrix)."""
    L = max(len(z) for z in Zs); M = np.full((len(Zs), L), np.nan)
    for i, z in enumerate(Zs): M[i, :len(z)] = z
    hi = np.zeros(len(Zs)); lo = np.zeros(len(Zs)); out = np.zeros(M.shape, bool)
    for t in range(L):
        v = M[:, t]; ok = ~np.isnan(v); vv = np.where(ok, v, 0.0)
        hi = np.where(ok, np.maximum(0.0, hi + vv - k), hi); lo = np.where(ok, np.maximum(0.0, lo - vv - k), lo)
        al = ok & ((hi > h) | (lo > h)); out[:, t] = al; hi = np.where(al, 0.0, hi); lo = np.where(al, 0.0, lo)
    return [out[i, :len(z)] for i, z in enumerate(Zs)]

# ------------------------------------------------------------------------------------------------ data
def fit_models(train):
    kf, itf = {}, {}
    for step in (5, 15):
        tr = [s for s in train if int(s.sampling_min.iloc[0]) == step]
        if tr: kf[step] = B.fit_kalman(tr, step); itf[step] = B.IForest(step, fp_rate=0.005).fit(tr)
    return kf, itf

def build(series, seed, kf, itf, preds, fold, ds):
    outs, evs = ES.inject_all(series, seed); lens = [len(s) for s in outs]
    d = np.load(preds); ser, row = d["series"], d["row"]; items = []
    for i, (s, e) in enumerate(zip(outs, evs)):
        step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy(); inw = np.zeros(len(s), bool)
        for ev in e.itertuples():
            a0, a1 = E.attribution_window(ev); inw |= (ts >= a0) & (ts <= a1)
        items.append(dict(s=s, e=e, ts=ts, inw=inw, step=step, group=(CV.rate_group(s) if CVMODE else str(step)), days=int(s.timestamp.dt.normalize().nunique()), pid=str(s.patient_id.iloc[0]), sc={}))
    for v, key in S1.items():
        for i, it in enumerate(items):
            arr = np.full(lens[i], np.nan, np.float32); m = ser == i; arr[row[m]] = d[key][m]; it["sc"][v] = arr
    for step in (5, 15):
        idx = [i for i, it in enumerate(items) if it["step"] == step]
        if not idx or step not in kf: continue
        Z, _ = B.innovations([outs[i] for i in idx], kf[step])
        for j, i in enumerate(idx):
            items[i]["sc"]["kalman_chi2"] = kal_score(Z[j], step); items[i]["z"] = Z[j]
        for j, F in zip(idx, B.features_for([outs[i] for i in idx], "glucose_obs", step)):
            items[j]["sc"]["iforest"] = (-itf[step].m.score_samples(F.fillna(itf[step].med).to_numpy())).astype(np.float32)
    return dict(fold=fold, seed=seed, items=items)

DATA = []
def load_all():
    if not CVMODE:
        tr = ES.load_series(ES.pick_persons(a, PR.SPLIT, "train", PR.TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, PR.SPLIT, "train", PR.MAX_DAYS)
        te = ES.load_series(ES.pick_persons(a, PR.SPLIT, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, PR.SPLIT, "test", PR.MAX_DAYS)
        kf, itf = fit_models(tr); print("fitted", {k: v for k, v in kf.items()}, flush=True)
        for seed in PR.EVAL_SEEDS: DATA.append(build(te, seed, kf, itf, f"data/interim/stage1_test_preds_seed{seed}.npz", 0, False))
        return kf, itf
    tab = CV.build_table(a)
    for k in range(CV.N_FOLDS):
        ptr, _, pte = CV.split(tab, k); train = CV.load(ptr, a); kf, itf = fit_models(train); test = CV.load(pte, a)
        for series, tmpl in ((test, "stage1_test_preds_seed{}.npz"), (CV.downsample(test), "stage1_ds15_preds_seed{}.npz")):
            for seed in PR.EVAL_SEEDS: DATA.append(build(series, seed, kf, itf, f"data/interim/cv/fold{k}/" + tmpl.format(seed), k, False))
        print("fold", k, "loaded; kalman", {s: (round(v['q'], 4), round(v['r'], 2)) for s, v in kf.items()}, flush=True)
    return None, None

# ------------------------------------------------------------------------------------------------ matching
def unit_refs(g, k): return [(di, i) for di, D in enumerate(DATA) if D["fold"] == k for i, it in enumerate(D["items"]) if it["group"] == g]

def alarms(v, refs, param):
    if v == "cusum":
        al = cusum_batch([DATA[di]["items"][i]["z"] for di, i in refs], param); return al
    return [(DATA[di]["items"][i]["sc"][v] >= param) & ~np.isnan(DATA[di]["items"][i]["sc"][v]) for di, i in refs]

def fa_of(v, refs, param):
    fa = days = 0
    for (di, i), al in zip(refs, alarms(v, refs, param)):
        it = DATA[di]["items"][i]; eps = E.episodes(E.full_alarm(al, it["s"]), it["ts"], it["step"])
        fa += len(eps) - sum(it["inw"][lo:hi + 1].any() for lo, hi in eps); days += it["days"]
    return fa / days if days else np.nan

def find_param(v, refs, target):
    """Smallest-strictness parameter whose pooled FA <= target (FA is non-increasing in the parameter), then bisection."""
    if v == "cusum": grid = np.geomspace(0.5, 400, 30)
    else:
        allp = np.concatenate([DATA[di]["items"][i]["sc"][v][~np.isnan(DATA[di]["items"][i]["sc"][v])] for di, i in refs])
        grid = np.unique(np.quantile(allp, np.linspace(0.85, 0.99995, 30)))
    fas = [fa_of(v, refs, t) for t in grid]; j = next((q for q, f in enumerate(fas) if f <= target), len(grid) - 1)
    if j == 0: return float(grid[0]), fas[0]
    lo, hi = grid[j - 1], grid[j]
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fa_of(v, refs, mid) <= target: hi = mid
        else: lo = mid
    return float(hi), fa_of(v, refs, hi)

def default_param(v, k, g):
    if v != "iforest": return DEF[v]
    return ITF[k][5 if g == "5" else 15].thr

def task(args):
    v, g, k = args; refs = unit_refs(g, k); thr_rows, cnt = [], []
    if not refs: return thr_rows, cnt
    plan = [(str(t), None) for t in TARGETS]
    if v in BASELINES: plan.append(("default", None))
    for tname, _ in plan:
        if tname == "default": t = default_param(v, k, g); fa = fa_of(v, refs, t)
        elif FIX:
            q = FIXTAB[(v, g, k, tname)]; t = float(q); fa = fa_of(v, refs, t)
        else: t, fa = find_param(v, refs, float(tname))
        thr_rows.append(dict(variant=v, group=g, fold=k, target_fa=tname, threshold=t, fold_fa=fa))
        for (di, i), al in zip(refs, alarms(v, refs, t)):
            it = DATA[di]["items"][i]; res = E.evaluate_series(it["s"], it["e"], al); ev = res["events"]
            base = dict(variant=v, group=g, fold=k, target_fa=tname, pid=it["pid"], inj_seed=DATA[di]["seed"])
            cnt.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=res["n_eps"], true_eps=res["true_eps"], days=res["n_days"]))
            for typ, gg in (ev.groupby("type") if len(ev) else []): cnt.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    return thr_rows, cnt

FIXTAB = {}
if FIX:
    _t = pd.read_csv(FIX); FIXTAB = {(r.variant, str(r.group), int(r.fold), str(r.target_fa)): r.threshold for r in _t.itertuples()}
ITF = {}
if __name__ == "__main__":
    _, _ = load_all()
    # IForest default thresholds per fold/rate (for the 'default' rows): refit cheaply by reading from fitted models is not stored -> recompute from items
    ITF = {}
    groups = sorted({it["group"] for D in DATA for it in D["items"]}); folds = sorted({D["fold"] for D in DATA})
    print("groups", groups, "folds", folds, flush=True)
    # default IForest threshold: store during fit
    if not CVMODE:
        tr = ES.load_series(ES.pick_persons(a, PR.SPLIT, "train", PR.TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, PR.SPLIT, "train", PR.MAX_DAYS)
        ITF[0] = {s: B.IForest(s, fp_rate=0.005).fit([x for x in tr if int(x.sampling_min.iloc[0]) == s]) for s in (5, 15)}
    else:
        tab = CV.build_table(a)
        for k in folds:
            ptr, _, _ = CV.split(tab, k); trk = CV.load(ptr, a); ITF[k] = {s: B.IForest(s, fp_rate=0.005).fit([x for x in trk if int(x.sampling_min.iloc[0]) == s]) for s in (5, 15)}
    VARS = list(S1) + list(BASELINES)
    jobs = [(v, g, k) for v in VARS for g in groups for k in folds]
    with Pool(12) as pool: out = pool.map(task, jobs, chunksize=1)
    pd.DataFrame([r for o in out for r in o[0]]).to_csv(OUT + "thresholds.csv", index=False)
    C = pd.DataFrame([r for o in out for r in o[1]]); C.to_csv(OUT + "counts.csv", index=False)
    TYPES = sorted(t for t in C.type.unique() if t != "__fa__")
    GR = {t: [t] for t in TYPES}; GR["ALL"] = TYPES; GR["ALL_ex_drift"] = [t for t in TYPES if t != "drift"]; GR["ALL_ex_dropout"] = [t for t in TYPES if t != "dropout"]; GR["bias+delay+stealthy"] = ["bias", "delay", "stealthy_meal"]
    PAIRS = [("stage1", b) for b in BASELINES] + [("stage1_base", b) for b in BASELINES] + [("stage1", "stage1_base")]
    rng = np.random.default_rng(PR.BOOT_SEED); est, diffs = [], []
    for (g, target), cg in C.groupby(["group", "target_fa"]):
        pids = np.array(sorted(cg.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); M = {}
        for v, gv in cg.groupby("variant"):
            piv = gv.groupby(["pid", "type"])[["n_events", "n_det", "n_eps", "true_eps", "days"]].sum()
            mat = {q: piv[q].unstack("type").reindex(pids).fillna(0.0) for q in ("n_events", "n_det")}; fa = piv.xs("__fa__", level="type").reindex(pids).fillna(0.0); res = {}
            for gn, ts_ in GR.items():
                cols = [t for t in ts_ if t in mat["n_events"].columns]; n = mat["n_events"][cols].sum(1).to_numpy(); dd = mat["n_det"][cols].sum(1).to_numpy()
                res[gn] = ((W @ dd) / np.maximum(W @ n, 1), dd.sum() / max(n.sum(), 1), n.sum() > 0, int(n.sum()))
            e = fa.n_eps.to_numpy() - fa.true_eps.to_numpy(); days = fa.days.to_numpy()
            res["__fa__"] = ((W @ e) / np.maximum(W @ days, 1), e.sum() / max(days.sum(), 1), True, int(days.sum())); M[v] = res
        for v, res in M.items():
            for gn, (bs, pt, ok, n) in res.items():
                if ok: est.append(dict(group=g, target_fa=target, variant=v, type_group=gn, estimate=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), n=n, n_persons=len(pids)))
        for x, y in PAIRS:
            if x not in M or y not in M: continue
            for gn in list(GR) + ["__fa__"]:
                if M[x][gn][2] and M[y][gn][2]:
                    d = M[x][gn][0] - M[y][gn][0]; lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
                    diffs.append(dict(group=g, target_fa=target, a=x, b=y, type_group=gn, diff=M[x][gn][1] - M[y][gn][1], ci_low=lo, ci_high=hi, excludes_zero=bool(lo > 0 or hi < 0), n=M[x][gn][3], n_persons=len(pids)))
    pd.DataFrame(est).to_csv(OUT + "recall.csv", index=False); D = pd.DataFrame(diffs); D.to_csv(OUT + "diff.csv", index=False)
    pd.set_option("display.width", 250); f = lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}]"
    Eg = pd.DataFrame(est); Eg["v"] = Eg.apply(f, axis=1)
    print(Eg[Eg.type_group.isin(["ALL", "__fa__"])].pivot_table(index=["group", "target_fa", "type_group"], columns="variant", values="v", aggfunc="first").to_string())
    D["v"] = D.apply(lambda r: f"{r['diff']:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]{'*' if r.excludes_zero else ''}", axis=1)
    for g in groups:
        for target in ("0.3", "0.5"):
            t = D[(D.group == g) & (D.target_fa == target) & (D.a == "stage1") & D.b.isin(BASELINES)]
            print(f"\n{g}, FA {target}: stage1 minus baseline (* = CI excludes 0)"); print(t.pivot_table(index="type_group", columns="b", values="v", aggfunc="first").to_string())
