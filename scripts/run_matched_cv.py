"""5-fold patient-level CV version of run_matched.py (needs scripts/run_stage1.py FOLD for FOLD = 0..4).
Recall of each stage-1 variant at the SAME false alarms per patient-day (0.3, 0.5). Groups:
  '5'   native 5-min series (all folds),   '15'  native 15-min series (all folds),
  'ds15' the 5-min series DOWNSAMPLED to 15 min (every 3rd reading; evaluation only; NOT the same as a real 15-min sensor).
Thresholds are matched PER FOLD (each fold has its own trained model, so scores of different folds are not comparable) on that
fold's test scores, then counts are pooled over folds. Patient-level paired bootstrap over ALL tested persons (each person is in exactly
one fold). Variants: base = no forecaster (rules + window), kalman = base + Kalman, lin_fc = base + linear forecast residual,
mlp_fc = DEPLOYED (base + tiny-MLP forecast residual)."""
import sys, json
sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR, cvsets as CV

TARGETS = (0.3, 0.5)
VAR = {"base": "abl_no_forecaster_p", "kalman": "abl_with_kalman_p", "mlp_fc": "cutoff_p", "lin_fc": "abl_with_linear_p"}
a = pd.read_parquet("data/splits/assignments.parquet"); tab = CV.build_table(a)
DATA = []        # one entry per (fold, seed, native|ds): dict(fold, items, P)
for k in range(CV.N_FOLDS):
    _, _, pte = CV.split(tab, k); test = CV.load(pte, a); sets = [("native", test, "stage1_test_preds_seed{}.npz"), ("ds", CV.downsample(test), "stage1_ds15_preds_seed{}.npz")]
    for name, series, tmpl in sets:
        lens = [len(s) for s in series]
        for seed in PR.EVAL_SEEDS:
            outs, evs = ES.inject_all(series, seed)
            d = np.load(f"data/interim/cv/fold{k}/" + tmpl.format(seed)); ser, row = d["series"], d["row"]
            P = {}
            for v, key in VAR.items():
                arr = [np.full(l, np.nan, np.float32) for l in lens]
                for i in range(len(outs)):
                    m = ser == i; arr[i][row[m]] = d[key][m]
                P[v] = arr
            items = []
            for i, (s, e) in enumerate(zip(outs, evs)):
                ts = s.timestamp.to_numpy(); inw = np.zeros(len(s), bool)
                for ev in e.itertuples():
                    a0, a1 = E.attribution_window(ev); inw |= (ts >= a0) & (ts <= a1)
                items.append(dict(s=s, e=e, ts=ts, inw=inw, step=int(s.sampling_min.iloc[0]), group=CV.rate_group(s),
                                  days=int(s.timestamp.dt.normalize().nunique()), pid=str(s.patient_id.iloc[0])))
            DATA.append(dict(fold=k, seed=seed, items=items, P=P))
    print("fold", k, "loaded", flush=True)

def fa_pooled(v, g, k, t):
    fa = days = 0
    for D in DATA:
        if D["fold"] != k: continue
        for i, it in enumerate(D["items"]):
            if it["group"] != g: continue
            p = D["P"][v][i]; al = (p >= t) & ~np.isnan(p)
            eps = E.episodes(E.full_alarm(al, it["s"]), it["ts"], it["step"])
            fa += len(eps) - sum(it["inw"][lo:hi + 1].any() for lo, hi in eps); days += it["days"]
    return (fa / days if days else np.nan)

def find_threshold(v, g, k, target):
    allp = [D["P"][v][i][~np.isnan(D["P"][v][i])] for D in DATA if D["fold"] == k for i, it in enumerate(D["items"]) if it["group"] == g]
    if not allp: return None
    allp = np.concatenate(allp); grid = np.unique(np.quantile(allp, np.linspace(0.85, 0.99995, 30))); fas = [fa_pooled(v, g, k, t) for t in grid]
    j = next((q for q, f in enumerate(fas) if f <= target), len(grid) - 1)
    if j == 0: return float(grid[0]), fas[0]
    lo, hi = grid[j - 1], grid[j]
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fa_pooled(v, g, k, mid) <= target: hi = mid
        else: lo = mid
    return float(hi), fa_pooled(v, g, k, hi)

def task(args):
    v, g, k = args; thr_rows, cnt = [], []
    for target in TARGETS:
        r = find_threshold(v, g, k, target)
        if r is None: return thr_rows, cnt
        t, fa = r; thr_rows.append(dict(variant=v, group=g, fold=k, target_fa=target, threshold=t, fold_fa=fa))
        for D in DATA:
            if D["fold"] != k: continue
            for i, it in enumerate(D["items"]):
                if it["group"] != g: continue
                p = D["P"][v][i]; al = (p >= t) & ~np.isnan(p); res = E.evaluate_series(it["s"], it["e"], al); ev = res["events"]
                base = dict(variant=v, group=g, fold=k, target_fa=target, pid=it["pid"], inj_seed=D["seed"])
                cnt.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=res["n_eps"], true_eps=res["true_eps"], days=res["n_days"]))
                for typ, gg in (ev.groupby("type") if len(ev) else []):
                    cnt.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    return thr_rows, cnt

if __name__ == "__main__":
    jobs = [(v, g, k) for v in VAR for g in ("5", "15", "ds15") for k in range(CV.N_FOLDS)]
    with Pool(12) as pool: out = pool.map(task, jobs, chunksize=1)
    pd.DataFrame([r for o in out for r in o[0]]).to_csv("results/cv/matched_fa_thresholds.csv", index=False)
    C = pd.DataFrame([r for o in out for r in o[1]]); C.to_csv("results/cv/matched_fa_counts.csv", index=False)
    TYPES = sorted(t for t in C.type.unique() if t != "__fa__")
    GR = {t: [t] for t in TYPES}; GR["ALL"] = TYPES; GR["ALL_ex_drift"] = [t for t in TYPES if t != "drift"]; GR["ALL_ex_dropout"] = [t for t in TYPES if t != "dropout"]; GR["bias+delay+stealthy"] = ["bias", "delay", "stealthy_meal"]
    PAIRS = [("mlp_fc", "base"), ("lin_fc", "base"), ("mlp_fc", "lin_fc"), ("kalman", "base"), ("mlp_fc", "kalman")]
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
            for gn in list(GR) + ["__fa__"]:
                if M[x][gn][2] and M[y][gn][2]:
                    d = M[x][gn][0] - M[y][gn][0]; lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
                    diffs.append(dict(group=g, target_fa=target, a=x, b=y, type_group=gn, diff=M[x][gn][1] - M[y][gn][1], ci_low=lo, ci_high=hi, excludes_zero=bool(lo > 0 or hi < 0), n=M[x][gn][3], n_persons=len(pids)))
    pd.DataFrame(est).to_csv("results/cv/matched_fa_recall.csv", index=False); D = pd.DataFrame(diffs); D.to_csv("results/cv/matched_fa_diff.csv", index=False)
    pd.set_option("display.width", 250); f = lambda r: f"{r.estimate:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]"
    Eg = pd.DataFrame(est); Eg["v"] = Eg.apply(f, axis=1)
    print(Eg[Eg.type_group.isin(["ALL", "ALL_ex_drift", "__fa__"])].pivot_table(index=["group", "target_fa", "type_group"], columns="variant", values="v", aggfunc="first").to_string())
    D["v"] = D.apply(lambda r: f"{r['diff']:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]{'*' if r.excludes_zero else ''}", axis=1)
    for g in ("15", "ds15", "5"):
        for target in TARGETS:
            t = D[(D.group == g) & (D.target_fa == target) & D.a.isin(["mlp_fc", "lin_fc"]) & D.b.isin(["base", "lin_fc"]) & ~((D.a == "lin_fc") & (D.b == "lin_fc"))]
            print(f"\n{g}, FA target {target}: difference in recall (* = CI excludes 0)"); print(t.pivot_table(index="type_group", columns=["a", "b"], values="v", aggfunc="first").to_string())
