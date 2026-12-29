"""5-fold CV version of run_uncertainty_gain.py: does uncertainty carry information beyond the anomaly score, on all CV-tested persons?
Same definitions (60-min blocks; positive = block of an event that stage 1 missed; negative = block with no event; logistic with
degree-2 terms, out-of-fold by patient groups). Differences from the single-split script: (1) pooled over the 5 folds (each fold's model
supplies p/u/rules for its own held-out persons), (2) groups '5', '15', 'ds15' reported separately, (3) the patient bootstrap
uses histogram-binned AUROCs (400 quantile bins per score) so 2000 resamples stay cheap; top-20% hit uses the pooled 80th percentile."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
from src import evalset as ES, evaluate as E, protocol as PR, cvsets as CV

a = pd.read_parquet("data/splits/assignments.parquet"); tab = CV.build_table(a); rows = []
for k in range(CV.N_FOLDS):
    thr = json.load(open(f"results/cv/fold{k}/stage1_config.json"))["thresholds"]["cutoff"]
    _, _, pte = CV.split(tab, k); test = CV.load(pte, a)
    for name, series, tmpl in (("native", test, "stage1_test_preds_seed{}.npz"), ("ds", CV.downsample(test), "stage1_ds15_preds_seed{}.npz")):
        lens = [len(s) for s in series]
        for seed in PR.EVAL_SEEDS:
            outs, evs = ES.inject_all(series, seed); d = np.load(f"data/interim/cv/fold{k}/" + tmpl.format(seed)); ser, row = d["series"], d["row"]
            def unpack(v, shape=()):
                out = [np.full((l,) + shape, np.nan, np.float32) for l in lens]
                for i in range(len(outs)):
                    m = ser == i; out[i][row[m]] = v[m]
                return out
            P = unpack(d["cutoff_p"]); UE = unpack(d["evidential_u"]); UN = unpack(d["ensemble5_u"]); R = unpack(d["rules"].astype(np.float32)); MB = unpack(d["members"], (5,))
            for si, (s, e) in enumerate(zip(outs, evs)):
                ts = s.timestamp.to_numpy(); key = ts.astype("datetime64[h]").astype("int64"); ok = ~np.isnan(P[si]); alarm = (P[si] >= thr) & ok
                df = pd.DataFrame(dict(k=key[ok], p=P[si][ok], ue=UE[si][ok], un=UN[si][ok], rng=(MB[si][ok].max(1) - MB[si][ok].min(1)), rl=R[si][ok]))
                b = df.groupby("k").max(); b["dis"] = ((b.rl > 0) != (b.p >= thr)).astype(float)
                has = np.zeros(len(b), bool); missed = np.zeros(len(b), bool); idx = {kk: i for i, kk in enumerate(b.index)}
                for ev in e.itertuples():
                    for kk in np.unique(key[(ts >= np.datetime64(ev.start)) & (ts <= np.datetime64(ev.end) + np.timedelta64(30, "m"))]):
                        if kk in idx: has[idx[kk]] = True
                    ds_, de_ = E.detection_window(ev); w = (ts >= ds_) & (ts <= de_)
                    if not (alarm & w).any():
                        for kk in np.unique(key[w]):
                            if kk in idx: missed[idx[kk]] = True
                keep = missed | ~has; o = b[keep].copy(); o["y"] = missed[keep].astype(int); o["pid"] = str(s.patient_id.iloc[0]); o["group"] = CV.rate_group(s); o["fold"] = k; o["seed"] = seed
                rows.append(o.reset_index(drop=True))
    print("fold", k, flush=True)
B = pd.concat(rows, ignore_index=True); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); B["lp"] = lg(B.p)
SETS = {"p": ["lp"], "p+evid": ["lp", "ue"], "p+ens": ["lp", "un"], "p+ens_range": ["lp", "rng"], "p+rules_nn_disagree": ["lp", "dis", "rl"], "p+all": ["lp", "ue", "un", "rng", "dis", "rl"]}
NB = 400; rng = np.random.default_rng(PR.BOOT_SEED); res = []
for grp, g in B.groupby("group"):
    g = g.reset_index(drop=True); y = g.y.to_numpy(); pids = np.array(sorted(g.pid.unique())); pi = pd.Categorical(g.pid, categories=pids).codes
    print(f"group {grp}: blocks {len(g)}, positives {int(y.sum())}, persons {len(pids)}", flush=True)
    oof = {}
    for name, cols in SETS.items():
        o = np.zeros(len(g))
        for tr, te in GroupKFold(5).split(g, y, g.pid):
            m = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(max_iter=300))
            m.fit(g.loc[tr, cols].to_numpy(), y[tr]); o[te] = m.decision_function(g.loc[te, cols].to_numpy())
        oof[name] = o
    W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); W = np.vstack([np.ones(len(pids)), W])   # row 0 = point estimate
    def hist(score):
        edges = np.unique(np.quantile(score, np.linspace(0, 1, NB + 1)[1:-1])); b = np.searchsorted(edges, score, side="right"); nb = len(edges) + 1
        pos = np.zeros((len(pids), nb)); neg = np.zeros((len(pids), nb)); np.add.at(pos, (pi[y == 1], b[y == 1]), 1); np.add.at(neg, (pi[y == 0], b[y == 0]), 1)
        return pos, neg, int(np.searchsorted(edges, np.quantile(score, 0.8), side="right"))
    def auroc_top(score):
        pos, neg, b80 = hist(score); Pm, Nm = W @ pos, W @ neg; cumN = np.cumsum(Nm, 1) - Nm
        au = (Pm * (cumN + 0.5 * Nm)).sum(1) / (Pm.sum(1) * Nm.sum(1)); top = Pm[:, b80:].sum(1) / Pm.sum(1); return au, top
    AU, TOP = {}, {}
    for n, s_ in oof.items(): AU[n], TOP[n] = auroc_top(s_)
    for n in oof:
        r = dict(group=grp, signal=n, auroc=AU[n][0], auroc_lo=np.percentile(AU[n][1:], 2.5), auroc_hi=np.percentile(AU[n][1:], 97.5), top20_hit=TOP[n][0], top20_lo=np.percentile(TOP[n][1:], 2.5), top20_hi=np.percentile(TOP[n][1:], 97.5),
                 n_blocks=len(g), n_positive=int(y.sum()), n_persons=len(pids))
        if n != "p":
            d = AU[n][1:] - AU["p"][1:]; r.update(gain_vs_p=AU[n][0] - AU["p"][0], gain_lo=np.percentile(d, 2.5), gain_hi=np.percentile(d, 97.5))
        res.append(r)
    neg_ = g.y == 0; res.append(dict(group=grp, signal="spearman(p,u) on event-free blocks: " + json.dumps({c: round(float(spearmanr(g.loc[neg_, "p"], g.loc[neg_, c])[0]), 3) for c in ("ue", "un", "rng", "dis")})))
R = pd.DataFrame(res); R.to_csv("results/cv/uncertainty_gain.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
print(R.round(3).to_string())
