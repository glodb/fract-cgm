"""5-fold patient-level cross-validation of the stage-1 + Kalman combinations of scripts/run_combo.py (OR, uncertain band, Kalman-first gate).
Per fold: tune the parameters on that fold's VALIDATION persons (injection seed 200) to false alarms <= 0.3 / 0.5 per patient-day, apply unchanged to the
fold's test persons (native series, and the same 5-min series downsampled to 15 min = 'ds15'), 10 injection seeds. Counts are pooled over folds, patient-level
paired bootstrap against stage 1 alone (tuned the same way). Needs scripts/rerun_val_scores.sh (validation scores per fold) and scripts/run_stage1.py FOLD (test scores).
Outputs results/cv/combo_*.csv."""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR, baselines as B, cvsets as CV
import run_baselines_matched as RB

TARGETS = (0.3, 0.5); a = pd.read_parquet("data/splits/assignments.parquet"); tab = CV.build_table(a)

def make_items(outs, evs, d, pkey, kf):
    ser, row = d["series"], d["row"]; items = []
    for i, (s, e) in enumerate(zip(outs, evs)):
        step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy(); inw = np.zeros(len(s), bool)
        for ev in e.itertuples():
            a0, a1 = E.attribution_window(ev); inw |= (ts >= a0) & (ts <= a1)
        p = np.full(len(s), np.nan, np.float32); m = ser == i; p[row[m]] = d[pkey][m]
        items.append(dict(s=s, e=e, ts=ts, inw=inw, step=step, days=int(s.timestamp.dt.normalize().nunique()), pid=str(s.patient_id.iloc[0]), p=p, group=CV.rate_group(s)))
    for step in (5, 15):
        idx = [i for i, it in enumerate(items) if it["step"] == step]
        if idx:
            Z, _ = B.innovations([outs[i] for i in idx], kf[step])
            for j, i in enumerate(idx): items[i]["k"] = RB.kal_score(Z[j], step)
    return items

def alarm(var, prm, it):
    p, k = it["p"], it["k"]; ok = ~np.isnan(p); pp = np.nan_to_num(p, nan=-1.0); kk = np.nan_to_num(k, nan=-1.0)
    if var == "stage1": return (pp >= prm["t1"]) & ok
    if var == "or": return ((pp >= prm["t1"]) | (kk >= prm["tk"])) & ok
    if var == "band": return ((pp >= prm["t1"]) | ((pp >= prm["lo"] * prm["t1"]) & (kk >= prm["tk"]))) & ok
    if var == "gate": return ((kk >= prm["khi"]) | ((kk >= prm["klo"]) & (pp >= prm["t1"]))) & ok

def fa_rate(var, prm, items):
    fa = days = 0
    for it in items:
        eps = E.episodes(E.full_alarm(alarm(var, prm, it), it["s"]), it["ts"], it["step"]); fa += len(eps) - sum(it["inw"][lo:hi + 1].any() for lo, hi in eps); days += it["days"]
    return fa / days

def recall(var, prm, items):
    n = d = 0
    for it in items:
        ev = E.evaluate_series(it["s"], it["e"], alarm(var, prm, it))["events"]; n += len(ev); d += int(ev.detected.sum()) if len(ev) else 0
    return d / max(n, 1)

def first_ok(fn, grid, target):
    fas = [fn(t) for t in grid]; j = next((q for q, f in enumerate(fas) if f <= target), None)
    if j is None: return None
    if j == 0: return float(grid[0])
    lo, hi = grid[j - 1], grid[j]
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fn(mid) <= target: hi = mid
        else: lo = mid
    return float(hi)

cnt, share, chosen_all = [], [], []
for k in range(CV.N_FOLDS):
    ptr, pva, pte = CV.split(tab, k); train = CV.load(ptr, a); kf, _ = RB.fit_models(train)
    vd = np.load(f"data/interim/cv/fold{k}/stage1_val_series_preds.npz"); vo, ve = ES.inject_all(CV.load(pva, a), PR.NN_VAL_INJ_SEED)
    VAL = make_items(vo, ve, vd, "cutoff_p", kf)
    pall = np.concatenate([it["p"][~np.isnan(it["p"])] for it in VAL]); kall = np.concatenate([it["k"][~np.isnan(it["k"])] for it in VAL]); KQ = lambda q: float(np.quantile(kall, q))
    PG = np.append(np.unique(np.quantile(pall, np.linspace(0.85, 0.99995, 30))), 1.01)
    solve = lambda var, prm, tg: first_ok(lambda t: fa_rate(var, dict(prm, t1=t), VAL), PG, tg)
    GRID = {"or": [dict(tk=KQ(q)) for q in (0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.99995)],
            "band": [dict(tk=KQ(q), lo=r) for q in (0.9, 0.97, 0.99, 0.995, 0.999) for r in (0.5, 0.7, 0.85)],
            "gate": [dict(khi=KQ(qh), klo=KQ(ql)) for qh in (0.999, 0.9995, 0.9999) for ql in (0.3, 0.6, 0.8)]}
    chosen = []
    for tg in TARGETS:
        chosen.append(dict(variant="stage1", target=tg, prm=dict(t1=solve("stage1", {}, tg))))
        for var, grid in GRID.items():
            best = None
            for g in grid:
                t1 = solve(var, g, tg)
                if t1 is None: continue
                p_ = dict(g, t1=t1); r = recall(var, p_, VAL)
                if best is None or r > best[0]: best = (r, p_)
            chosen.append(dict(variant=var, target=tg, prm=best[1], val_recall=best[0]))
    for c in chosen: chosen_all.append(dict(fold=k, variant=c["variant"], target_fa=c["target"], val_recall=c.get("val_recall", np.nan), **c["prm"]))
    print("fold", k, "tuned", [(c["variant"], c["target"], round(c.get("val_recall", np.nan), 3)) for c in chosen if c["variant"] == "band"], flush=True)
    test = CV.load(pte, a)
    for series, tmpl in ((test, "stage1_test_preds_seed{}.npz"), (CV.downsample(test), "stage1_ds15_preds_seed{}.npz")):
        for seed in PR.EVAL_SEEDS:
            outs, evs = ES.inject_all(series, seed); items = make_items(outs, evs, np.load(f"data/interim/cv/fold{k}/" + tmpl.format(seed)), "cutoff_p", kf)
            for c in chosen:
                for it in items:
                    al = alarm(c["variant"], c["prm"], it); r = E.evaluate_series(it["s"], it["e"], al); ev = r["events"]
                    base = dict(variant=c["variant"], target_fa=c["target"], group=it["group"], fold=k, pid=it["pid"], inj_seed=seed)
                    cnt.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
                    for typ, g in (ev.groupby("type") if len(ev) else []): cnt.append(dict(base, type=typ, n_events=len(g), n_det=int(g.detected.sum()), n_eps=0, true_eps=0, days=0))
                    if seed == 1 and c["variant"] in ("band", "gate"):
                        p, kk = np.nan_to_num(it["p"], nan=-1), np.nan_to_num(it["k"], nan=-1); v = ~np.isnan(it["p"])
                        used = ((p >= c["prm"]["lo"] * c["prm"]["t1"]) & (p < c["prm"]["t1"])) if c["variant"] == "band" else ((kk >= c["prm"]["klo"]) & (kk < c["prm"]["khi"]))
                        share.append(dict(variant=c["variant"], target_fa=c["target"], group=it["group"], n=int(v.sum()), n_used=int((used & v).sum())))
    print("fold", k, "test done", flush=True)

pd.DataFrame(chosen_all).to_csv("results/cv/combo_params.csv", index=False)
C = pd.DataFrame(cnt); C.to_csv("results/cv/combo_counts.csv.gz", index=False)
sh = pd.DataFrame(share).groupby(["variant", "target_fa", "group"])[["n", "n_used"]].sum().reset_index(); sh["share_second_stage"] = sh.n_used / sh.n; sh.to_csv("results/cv/combo_share.csv", index=False)
TYPES = sorted(t for t in C.type.unique() if t != "__fa__")
GR = {t: [t] for t in TYPES}; GR["ALL"] = TYPES; GR["ALL_ex_drift"] = [t for t in TYPES if t != "drift"]; GR["ALL_ex_dropout"] = [t for t in TYPES if t != "dropout"]; GR["bias+delay+stealthy"] = ["bias", "delay", "stealthy_meal"]
rng = np.random.default_rng(PR.BOOT_SEED); est, diffs = [], []
for (g_, target), cg in C.groupby(["group", "target_fa"]):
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
            if ok: est.append(dict(group=g_, target_fa=target, variant=v, type_group=gn, estimate=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), n=n, n_persons=len(pids)))
    for x in ("or", "band", "gate"):
        for gn in list(GR) + ["__fa__"]:
            if M[x][gn][2] and M["stage1"][gn][2]:
                d = M[x][gn][0] - M["stage1"][gn][0]; lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
                diffs.append(dict(group=g_, target_fa=target, a=x, b="stage1", type_group=gn, diff=M[x][gn][1] - M["stage1"][gn][1], ci_low=lo, ci_high=hi, excludes_zero=bool(lo > 0 or hi < 0), n=M[x][gn][3], n_persons=len(pids)))
pd.DataFrame(est).to_csv("results/cv/combo_recall.csv", index=False); D = pd.DataFrame(diffs); D.to_csv("results/cv/combo_diff.csv", index=False)
pd.set_option("display.width", 250); D["v"] = D.apply(lambda r: f"{r['diff']:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]{'*' if r.excludes_zero else ''}", axis=1)
print(D[D.type_group.isin(["ALL", "__fa__", "pisa", "bias", "stealthy_meal", "delay"])].pivot_table(index=["group", "target_fa", "type_group"], columns="a", values="v", aggfunc="first").to_string())
print(sh.to_string())
