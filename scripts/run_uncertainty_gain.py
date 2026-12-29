"""Does uncertainty carry information BEYOND the anomaly score? (decides whether we may call the cascade 'uncertainty-aware')
Unit: 60-min clock-aligned block. Positive = block overlapping the first-60-min detection window of an event that stage 1
(cutoff, alert threshold from validation) MISSED. Negative = block overlapping no event. Same 97 test series, seeds 1-10.
Signals per block (max over scored readings):  p = anomaly score; u_evid = evidential uncertainty; u_ens = SD of the 5 ensemble
members; u_rng = range of members; rules = any hard rule fired; dis = rules and network disagree (exactly one says alarm).
Score of a block = out-of-fold prediction of a logistic model (degree-2 terms), patient-grouped 5-fold CV.
Gain = AUROC(p + signal) - AUROC(p); 95% CI by patient-level bootstrap (BOOT_N resamples, same persons for both AUROCs)."""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
from src import evalset as ES, evaluate as E, protocol as PR, stage1_models as M

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
thr = json.load(open("results/stage1_config.json"))["thresholds"]["cutoff"]
lens = [len(s) for s in test]
rows = []
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(test, seed)
    d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz"); ser, row = d["series"], d["row"]
    def unpack(v, shape=()):
        out = [np.full((l,) + shape, np.nan, np.float32) for l in lens]
        for i in range(len(outs)):
            m = ser == i; out[i][row[m]] = v[m]
        return out
    P = unpack(d["cutoff_p"]); UE = unpack(d["evidential_u"]); UN = unpack(d["ensemble5_u"]); R = unpack(d["rules"].astype(np.float32))
    MB = unpack(d["members"], (5,))
    for si, (s, e) in enumerate(zip(outs, evs)):
        ts = s.timestamp.to_numpy(); key = ts.astype("datetime64[h]").astype("int64"); step = int(s.sampling_min.iloc[0])
        ok = ~np.isnan(P[si]); alarm = (P[si] >= thr) & ok
        df = pd.DataFrame(dict(k=key[ok], p=P[si][ok], ue=UE[si][ok], un=UN[si][ok], rng=(MB[si][ok].max(1) - MB[si][ok].min(1)), rl=R[si][ok]))
        b = df.groupby("k").max()
        b["dis"] = ((b.rl > 0) != (b.p >= thr)).astype(float)
        has_event = np.zeros(len(b), bool); missed = np.zeros(len(b), bool); idx = {k: i for i, k in enumerate(b.index)}
        for ev in e.itertuples():
            st0, en0 = np.datetime64(ev.start), np.datetime64(ev.end) + np.timedelta64(30, "m")
            for k in np.unique(key[(ts >= st0) & (ts <= en0)]):
                if k in idx: has_event[idx[k]] = True
            ds, de = E.detection_window(ev); w = (ts >= ds) & (ts <= de)
            if not (alarm & w).any():
                for k in np.unique(key[w]):
                    if k in idx: missed[idx[k]] = True
        keep = missed | ~has_event
        o = b[keep].copy(); o["y"] = missed[keep].astype(int); o["pid"] = str(s.patient_id.iloc[0]); o["step"] = step; o["seed"] = seed
        o["alarmed"] = (o.p >= thr)
        rows.append(o.reset_index(drop=True))
    print("seed", seed, flush=True)
B = pd.concat(rows, ignore_index=True); B.to_csv("data/interim/uncertainty_gain_blocks.csv.gz", index=False)
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
B["lp"] = lg(B.p)
SETS = {"p": ["lp"], "p+evid": ["lp", "ue"], "p+ens": ["lp", "un"], "p+ens_range": ["lp", "rng"], "p+rules_nn_disagree": ["lp", "dis", "rl"],
        "p+all": ["lp", "ue", "un", "rng", "dis", "rl"]}
SINGLE = {"u_evid_alone": "ue", "u_ens_alone": "un", "p_alone_raw": "p"}
res, boots = [], []
rng = np.random.default_rng(PR.BOOT_SEED)
for step, g in B.groupby("step"):
    g = g.reset_index(drop=True); pids = g.pid.unique(); y = g.y.to_numpy()
    print(f"step {step}: blocks {len(g)}, positives {int(y.sum())}, persons {len(pids)}", flush=True)
    oof = {}
    for name, cols in SETS.items():
        o = np.zeros(len(g))
        for tr, te in GroupKFold(5).split(g, y, g.pid):
            mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                                LogisticRegression(C=1.0, max_iter=300))
            mdl.fit(g.loc[tr, cols].to_numpy(), y[tr]); o[te] = mdl.decision_function(g.loc[te, cols].to_numpy())
        oof[name] = o
    for n, c in SINGLE.items(): oof[n] = g[c].to_numpy()
    # correlation of each uncertainty with the score (blocks with no event, so it is not driven by labels)
    neg = g.y == 0
    cor = {c: float(spearmanr(g.loc[neg, "p"], g.loc[neg, c])[0]) for c in ("ue", "un", "rng", "dis")}
    # bootstrap persons
    idx_by = {p: np.flatnonzero(g.pid.to_numpy() == p) for p in pids}
    stats = {n: [] for n in oof}; gains = {n: [] for n in SETS if n != "p"}; rec = {n: [] for n in oof}
    for _ in range(PR.BOOT_N):
        pick = rng.choice(pids, len(pids)); ii = np.concatenate([idx_by[p] for p in pick]); yy = y[ii]
        if yy.sum() == 0: continue
        au = {n: M.auroc(oof[n][ii], yy) for n in oof}
        for n in oof: stats[n].append(au[n])
        for n in gains: gains[n].append(au[n] - au["p"])
        for n in oof:                                    # share of positives in the top 20% of blocks
            t = np.quantile(oof[n][ii], 0.8); rec[n].append(float((oof[n][ii][yy == 1] >= t).mean()))
    full = {n: M.auroc(oof[n], y) for n in oof}
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    for n in oof:
        lo, hi = ci(stats[n]); rlo, rhi = ci(rec[n])
        r = dict(sampling_min=step, signal=n, auroc=full[n], auroc_lo=lo, auroc_hi=hi, top20_hit=float((oof[n][y == 1] >= np.quantile(oof[n], .8)).mean()), top20_lo=rlo, top20_hi=rhi)
        if n in gains: g_lo, g_hi = ci(gains[n]); r.update(gain_vs_p=full[n] - full["p"], gain_lo=g_lo, gain_hi=g_hi)
        res.append(r)
    # restricted: blocks stage 1 did NOT alarm on (the ones the phone would have to rescue)
    q = ~g.alarmed.to_numpy()
    for n in ("p_alone_raw", "u_evid_alone", "u_ens_alone", "p+all"):
        res.append(dict(sampling_min=step, signal=n + " [non-alarmed blocks only]", auroc=M.auroc(oof[n][q], y[q])))
    res.append(dict(sampling_min=step, signal="spearman(p,u) on event-free blocks: " + json.dumps({k: round(v, 3) for k, v in cor.items()})))
R = pd.DataFrame(res); R.to_csv("results/uncertainty_gain.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(R.round(3).to_string())
