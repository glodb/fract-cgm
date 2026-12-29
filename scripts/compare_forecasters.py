"""Choose the forecaster architecture on VALIDATION persons (never on test). Variants of the stage-1 input:
none (rules + window only), linear, mlp (current), cnn, cnn_gru. Everything else identical (same train data, same classifier,
same seeds). Forecasters are trained on clean train series, the stage-1 classifier on injected train series (seeds 100, 101);
comparison on the validation persons injected with FRESH seeds 201-205 (not used for any early stopping or threshold),
at matched false alarms per day (0.3, 0.5) per sampling rate, patient-level paired bootstrap vs the MLP.
Selection rule (fixed in advance): a candidate replaces the MLP only if its overall event recall at BOTH false-alarm targets is higher
than the MLP's with a paired-bootstrap 95% CI above zero for the 5-min AND 15-min groups pooled; otherwise the MLP stays."""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from src import evalset as ES, baselines as B, evaluate as E, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc
torch.set_num_threads(4)
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
VARIANTS = ["none", "linear", "mlp", "cnn", "cnn_gru"]; EVAL_SEEDS = (201, 202, 203, 204, 205); TARGETS = (0.3, 0.5)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
train = ES.load_series(ES.pick_persons(a, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, SP, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
kf = {st: B.fit_kalman([s for s in train if int(s.sampling_min.iloc[0]) == st], st) for st in (5, 15)}; lim = F.fit_rate_limits(train)
gcol = lambda s_: s_.glucose_mgdl.where(~s_.is_gap).to_numpy(float)
tr_out = [o for sd in PR.NN_TRAIN_INJ_SEEDS for o in ES.inject_all(train, sd)[0]]; va_out, _ = ES.inject_all(val, PR.NN_VAL_INJ_SEED)
ev = [ES.inject_all(val, sd) for sd in EVAL_SEEDS]
base_tr, base_va = F.build_features(tr_out, kf, lim), F.build_features(va_out, kf, lim); base_ev = [F.build_features(o, kf, lim) for o, _ in ev]
log("features built", len(tr_out), len(va_out), "eval series per seed", len(val))
BASE = F.RULE_COLS + F.WINDOW_COLS
grace = np.timedelta64(E.GRACE_MIN, "m")

def stack(series, feats, sc, cols, tr):
    X, Y, Ms = [], [], []
    for s, f in zip(series, feats):
        y, m = F.labels_and_mask(s, tr); X.append(sc.transform(f[cols])); Y.append(y); Ms.append(m)
    return X, Y, Ms
def fa_pool(pl, items, g, t):
    fa = days = 0
    for p, it in zip(pl, items):
        if it["g"] != g: continue
        al = (p >= t) & ~np.isnan(p); eps = E.episodes(E.full_alarm(al, it["s"]), it["ts"], it["step"]); fa += len(eps) - sum(it["inw"][lo:hi + 1].any() for lo, hi in eps); days += it["days"]
    return fa / days
items = []
for outs, evs in ev:
    for s, e in zip(outs, evs):
        ts = s.timestamp.to_numpy(); inw = np.zeros(len(s), bool)
        for e_ in e.itertuples():
            a0, a1 = E.attribution_window(e_); inw |= (ts >= a0) & (ts <= a1)
        items.append(dict(s=s, e=e, ts=ts, inw=inw, step=int(s.sampling_min.iloc[0]), g=str(int(s.sampling_min.iloc[0])), days=int(s.timestamp.dt.normalize().nunique()), pid=str(s.patient_id.iloc[0])))
flat_ev = [(o, e_) for outs, evs in ev for o, e_ in zip(outs, evs)]
rows, params, rmse = [], {}, {}
for v in VARIANTS:
    if v == "none": cols = BASE; nets = None
    else:
        nets = Fc.fit_forecasters(train, val, gcol, kind=v); cols = BASE + Fc.FC_COLS; params[v] = {st: nets[st].n_params() for st in nets}
        # forecast quality on the clean validation persons (mg/dL, next reading)
        se = {5: [0.0, 0], 15: [0.0, 0]}
        for s in val:
            st = int(s.sampling_min.iloc[0]); g = gcol(s); X, y, idx = Fc.make_samples(g, s.timestamp.to_numpy(), st)
            if len(y): e_ = Fc.forecast(nets[st], X) - g[idx]; se[st][0] += float((e_ ** 2).sum()); se[st][1] += len(e_)
        rmse[v] = {st: float(np.sqrt(a_ / max(n_, 1))) for st, (a_, n_) in se.items()}
    def feat(series, base): 
        return base if nets is None else [pd.concat([f, c], axis=1) for f, c in zip(base, Fc.features(series, nets))]
    ftr, fva = feat(tr_out, base_tr), feat(va_out, base_va); sc = F.Scaler().fit([f[cols] for f in ftr])
    Xt, Yt, Mt = stack(tr_out, ftr, sc, cols, True); Xv, Yv, Mv = stack(va_out, fva, sc, cols, True)
    cat = lambda L, m: np.concatenate([x[mm] for x, mm in zip(L, m)])
    net = M.train_one("cutoff", cat(Xt, Mt), cat(Yt, Mt), cat(Xv, Mv), cat(Yv, Mv), seed=0)
    pl = []
    for (outs, _), bf in zip(ev, base_ev):
        fe = feat(outs, bf); X_, _, M_ = stack(outs, fe, sc, cols, False)
        for x, o in zip(X_, outs):
            p = M.predict("cutoff", [net], x, None)[0].astype(np.float32); p[np.isnan(o.glucose_obs.to_numpy(float))] = np.nan; pl.append(p)
    for g in ("5", "15"):
        allp = np.concatenate([p[~np.isnan(p)] for p, it in zip(pl, items) if it["g"] == g]); grid = np.unique(np.quantile(allp, np.linspace(0.85, 0.99995, 30)))
        fas = [fa_pool(pl, items, g, t) for t in grid]
        for target in TARGETS:
            j = next((k for k, f in enumerate(fas) if f <= target), len(grid) - 1); lo, hi = grid[max(j - 1, 0)], grid[j]
            for _ in range(9):
                mid = 0.5 * (lo + hi)
                if fa_pool(pl, items, g, mid) <= target: hi = mid
                else: lo = mid
            for p, it, (o, e_) in zip(pl, items, flat_ev):
                if it["g"] != g: continue
                al = (p >= hi) & ~np.isnan(p); r = E.evaluate_series(o, e_, al); evr = r["events"]
                base = dict(variant=v, group=g, target_fa=target, pid=it["pid"])
                rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
                for typ, gg in (evr.groupby("type") if len(evr) else []): rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    log("variant", v, "done", params.get(v), rmse.get(v))
C = pd.DataFrame(rows); C.to_csv("results/forecaster_compare_val_counts.csv", index=False)
TYPES = sorted(t for t in C.type.unique() if t != "__fa__"); GR = {"ALL": TYPES, "ALL_ex_drift": [t for t in TYPES if t != "drift"], "ALL_ex_dropout": [t for t in TYPES if t != "dropout"], "pisa": ["pisa"], "bias": ["bias"], "bias+delay+stealthy": ["bias", "delay", "stealthy_meal"]}
rng = np.random.default_rng(PR.BOOT_SEED); out = []
def rec(piv, W, types):
    n = piv["n_events"].unstack("type").reindex(columns=types).fillna(0.0).to_numpy(); d = piv["n_det"].unstack("type").reindex(columns=types).fillna(0.0).to_numpy()
    return (W @ d.sum(1)) / np.maximum(W @ n.sum(1), 1), d.sum() / max(n.sum(), 1)
for target in TARGETS:
    for grp in ("5", "15", "both"):
        cg = C[(C.target_fa == target) & ((C.group == grp) if grp != "both" else True)]; pids = np.array(sorted(cg.pid.unique()))
        W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); R = {}
        for v, gv in cg.groupby("variant"):
            piv = gv.groupby(["pid", "type"])[["n_events", "n_det"]].sum()
            piv = piv.reindex(pd.MultiIndex.from_product([pids, sorted(piv.index.get_level_values(1).unique())], names=["pid", "type"])).fillna(0.0)
            R[v] = {gn: rec(piv.loc[(slice(None), [t for t in ts_]), :] if False else piv, W, [t for t in ts_ if t in piv.index.get_level_values(1)]) for gn, ts_ in GR.items()}
        for v in R:
            for gn in GR:
                bs, pt = R[v][gn]; d = bs - R["mlp"][gn][0]
                out.append(dict(target_fa=target, group=grp, variant=v, types=gn, recall=pt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), diff_vs_mlp=pt - R["mlp"][gn][1],
                                diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5), n_persons=len(pids)))
O = pd.DataFrame(out); O.to_csv("results/forecaster_compare_val.csv", index=False)
json.dump(dict(params=params, val_clean_rmse=rmse, eval_seeds=EVAL_SEEDS), open("results/forecaster_compare_val_meta.json", "w"), indent=1)
pd.set_option("display.width", 250); O["v"] = O.apply(lambda r: f"{r.recall:.3f} ({r.diff_vs_mlp:+.3f} [{r.diff_lo:+.3f},{r.diff_hi:+.3f}])", axis=1)
print("params", params, "\nval clean RMSE", rmse)
for gn in ("ALL", "pisa", "bias+delay+stealthy"):
    print("\n", gn, "(recall, difference vs mlp)"); print(O[O.types == gn].pivot_table(index=["target_fa", "group"], columns="variant", values="v", aggfunc="first")[VARIANTS].to_string())
