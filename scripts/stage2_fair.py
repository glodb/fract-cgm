"""Stage 2, fair comparison of XGBoost / 1D-CNN / GRU (E18, second pass). Same task as scripts/run_stage2.py, with three changes made on principle:
  1. Drift windows are excluded from training and from model selection (as in stage 1: a days-long offset that starts at 0 looks normal for hours, so
     labelling its windows 'anomalous' only teaches the model to alarm on normal-looking data). Drift is still scored at test, separately.
  2. Every model gets a validation-only hyper-parameter search with the SAME selection rule: highest validation AUROC of the anomaly score
     1 - P(normal) on anomalous (no drift) vs normal windows; ties are not broken by anything seen on test persons.
        XGBoost : window length {6, 12, 24} h x tree depth {4, 6, 8}
        CNN     : input encoding {abs, rel} x width {24, 48} x learning rate {1e-3, 3e-3}
        GRU     : input encoding {abs, rel} x hidden units {32, 64}     (lr 2e-3)
     The window length found for XGBoost (per rate) is used for the networks (window study done once, on the cheapest model).
  3. The chosen configuration is retrained with 5 seeds (different network initialisation / batch order / tree subsampling) and tested on the test persons
     (injection seeds 1-10); results are the mean over the 5 training seeds, with the spread across seeds reported next to the patient-level CI.
Validation: validation persons, injection seeds 200-204. Training: train persons, injection seeds 100 and 101. Test persons are not touched in 'tune'.
Usage: stage2_fair.py tune | stage2_fair.py final"""
import sys, json, time, itertools
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, torch.nn as nn
import xgboost as xgb
from src import evalset as ES, protocol as PR, stage2 as S2

MODE = sys.argv[1]; torch.set_num_threads(8); t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
a_ = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
train = ES.load_series(ES.pick_persons(a_, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a_, SP, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a_, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a_, SP, "val", PR.MAX_DAYS)
VAL_SEEDS = (200, 201, 202, 203, 204)
RATES = (5, 15); NT = len(S2.TYPES); DRIFT = S2.TIX["drift"]; WINDOWS = (360, 720, 1440)
NORM_KEEP = {5: 0.08, 15: 0.25}; ANOM_KEEP = {5: 0.5, 15: 1.0}

def build(series, seeds, rate, window_min, keep_normal, keep_anom, rng):
    Ws, Ls = [], []
    for sd in seeds:
        outs, _ = ES.inject_all([s for s in series if int(s.sampling_min.iloc[0]) == rate], sd)
        for s in outs:
            W, lab, v = S2.series_windows(s, rate, window_min)
            keep = v & (lab != DRIFT) & (rng.random(len(lab)) < np.where(lab > 0, keep_anom, keep_normal))
            Ws.append(W[keep]); Ls.append(lab[keep])
    return np.concatenate(Ws), np.concatenate(Ls)

class CNN(nn.Module):
    def __init__(s, cin, w):
        super().__init__(); c2 = int(w * 4 / 3); s.c1 = nn.Conv1d(cin, w, 5, padding=2); s.c2 = nn.Conv1d(w, c2, 5, stride=2, padding=2); s.c3 = nn.Conv1d(c2, c2, 3, stride=2, padding=1)
        s.fc = nn.Sequential(nn.Linear(2 * c2, 32), nn.ReLU(), nn.Linear(32, NT))
    def forward(s, x):
        h = torch.relu(s.c3(torch.relu(s.c2(torch.relu(s.c1(x)))))); return s.fc(torch.cat([h.mean(2), h.amax(2)], 1))
class GRU(nn.Module):
    def __init__(s, cin, h):
        super().__init__(); s.g = nn.GRU(cin, h, batch_first=True); s.fc = nn.Linear(h, NT)
    def forward(s, x): return s.fc(s.g(x.transpose(1, 2))[1][0])
nparams = lambda m: sum(p.numel() for p in m.parameters())

def auroc(score, pos):
    from scipy.stats import rankdata
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def train_nn(kind, cfg, Wtr, ytr, Wva, yva, seed, max_ep=40, patience=4):
    enc = cfg["enc"]; cin = 3 if enc == "abs" else 4
    torch.manual_seed(seed); m = CNN(cin, cfg["width"]) if kind == "cnn" else GRU(cin, cfg["hidden"]); opt = torch.optim.Adam(m.parameters(), cfg["lr"])
    c = np.bincount(ytr, minlength=NT) + 1; cw = torch.tensor(np.sqrt(c.max() / c), dtype=torch.float32); lf = nn.CrossEntropyLoss(weight=cw)
    Xtr = torch.from_numpy(S2.raw_channels(Wtr, enc)); Ytr = torch.from_numpy(ytr); Xva = torch.from_numpy(S2.raw_channels(Wva, enc)); Yva = torch.from_numpy(yva)
    best, bs, bad = 1e9, None, 0
    for ep in range(max_ep):
        m.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; opt.zero_grad(); lf(m(Xtr[b]), Ytr[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = float(np.mean([lf(m(Xva[i:i + 4096]), Yva[i:i + 4096]).item() for i in range(0, len(Xva), 4096)]))
        if vl < best - 1e-4: best, bs, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(bs); m.eval(); return m, best, ep + 1

def train_xgb(cfg, Ftr, ytr, Fva, yva, rate, seed):
    cls = np.unique(ytr); remap = {c: i for i, c in enumerate(cls)}
    c = np.bincount(ytr, minlength=NT).astype(float) + 1; w = (c.max() / c) ** 0.5; sw = (w / w[ytr].mean())[ytr]
    mx = xgb.XGBClassifier(objective="multi:softprob", n_estimators=500, max_depth=cfg["depth"], learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8,
                           early_stopping_rounds=25, eval_metric="mlogloss", random_state=seed, num_class=len(cls))
    mx.classes_full = cls; keep = np.isin(yva, cls)
    mx.fit(Ftr, np.vectorize(remap.get)(ytr), sample_weight=sw, eval_set=[(Fva[keep], np.vectorize(remap.get)(yva[keep]))], verbose=False); return mx

def predict(model, kind, W, step, cfg):
    if kind == "xgb":
        P = np.zeros((len(W), NT), np.float32); P[:, model.classes_full] = model.predict_proba(S2.features(W, step)); return P
    out = []
    with torch.no_grad():
        for i in range(0, len(W), 8192): out.append(torch.softmax(model(torch.from_numpy(S2.raw_channels(W[i:i + 8192], cfg["enc"]))), 1).numpy())
    return np.concatenate(out)

def val_scores(P, y):
    an = (y > 0); pr = P.argmax(1)
    return dict(val_auroc=auroc(1 - P[:, 0], an), val_type_acc=float((pr[an] == y[an]).mean()), val_fp=float((pr[~an] > 0).mean()))

if MODE == "tune":
    rows, best = [], {}
    for rate in RATES:
        rng = np.random.default_rng(0)
        data = {}
        def get(wm):
            if wm not in data:
                data[wm] = (build(train, PR.NN_TRAIN_INJ_SEEDS, rate, wm, NORM_KEEP[rate], ANOM_KEEP[rate], rng), build(val, VAL_SEEDS, rate, wm, NORM_KEEP[rate] / 2, 1.0, np.random.default_rng(1)))
                (Wt, yt), (Wv, yv) = data[wm]; log(f"rate {rate} window {wm}: train {len(yt)} (anomalous {np.mean(yt>0):.3f}), val {len(yv)} (anomalous {np.mean(yv>0):.3f})")
            return data[wm]
        # 1) XGBoost: window x depth
        res = []
        for wm in WINDOWS:
            (Wt, yt), (Wv, yv) = get(wm); Ft, Fv = S2.features(Wt, rate), S2.features(Wv, rate)
            for depth in (4, 6, 8):
                cfg = dict(window=wm, depth=depth); mx = train_xgb(cfg, Ft, yt, Fv, yv, rate, 0); r = dict(rate=rate, model="xgb", **cfg, **val_scores(np.where(False, 0, predict(mx, "xgb", Wv, rate, cfg)), yv))
                rows.append(r); res.append(r); log(r)
        bx = max(res, key=lambda r: r["val_auroc"]); best[f"xgb_{rate}"] = {k: bx[k] for k in ("window", "depth")}; wm = bx["window"]
        # 2) networks at the chosen window
        (Wt, yt), (Wv, yv) = get(wm)
        grids = {"cnn": [dict(enc=e, width=w, lr=lr) for e, w, lr in itertools.product(("abs", "rel"), (24, 48), (1e-3, 3e-3))],
                 "gru": [dict(enc=e, hidden=h, lr=2e-3) for e, h in itertools.product(("abs", "rel"), (32, 64))]}
        for kind in ("cnn", "gru"):
            res = []
            for cfg in grids[kind]:
                m, vl, ep = train_nn(kind, cfg, Wt, yt, Wv, yv, 0); r = dict(rate=rate, model=kind, window=wm, **cfg, val_loss=vl, epochs=ep, params=nparams(m), **val_scores(predict(m, kind, Wv, rate, cfg), yv))
                rows.append(r); res.append(r); log(r)
            bn = max(res, key=lambda r: r["val_auroc"]); best[f"{kind}_{rate}"] = {k: bn[k] for k in ("window", "enc", "lr") + (("width",) if kind == "cnn" else ("hidden",))}
        del data
        pd.DataFrame(rows).to_csv("results/stage2_tuning.csv", index=False); json.dump(best, open("results/stage2_best.json", "w"), indent=1)
    log("tuning done", best)
    sys.exit(0)

# ======================================================================= final: 5 seeds, test persons
test = ES.load_series(ES.pick_persons(a_, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a_, SP, "test", PR.MAX_DAYS)
BEST = json.load(open("results/stage2_best.json")); THR1 = json.load(open("results/stage1_config.json"))["thresholds"]["cutoff"]
MSEEDS = (0, 1, 2, 3, 4); ESC = (10, 20, 30); BINS = np.linspace(0, 1, 201)
MODELS, META = {}, {}
for rate in RATES:
    rng = np.random.default_rng(0)
    for kind in ("xgb", "cnn", "gru"):
        cfg = BEST[f"{kind}_{rate}"]; wm = cfg["window"]
        if (rate, wm) not in globals().setdefault("_D", {}):
            _D[(rate, wm)] = (build(train, PR.NN_TRAIN_INJ_SEEDS, rate, wm, NORM_KEEP[rate], ANOM_KEEP[rate], np.random.default_rng(0)), build(val, VAL_SEEDS, rate, wm, NORM_KEEP[rate] / 2, 1.0, np.random.default_rng(1)))
        (Wt, yt), (Wv, yv) = _D[(rate, wm)]
        if kind == "xgb": Ft, Fv = S2.features(Wt, rate), S2.features(Wv, rate)
        for ms in MSEEDS:
            if kind == "xgb": m = train_xgb(cfg, Ft, yt, Fv, yv, rate, ms); META[f"{kind}_{rate}_{ms}"] = dict(trees=int(m.best_iteration + 1), **cfg)
            else: m, vl, ep = train_nn(kind, cfg, Wt, yt, Wv, yv, ms); META[f"{kind}_{rate}_{ms}"] = dict(params=nparams(m), val_loss=vl, epochs=ep, **cfg)
            MODELS[(kind, rate, ms)] = m; META[f"{kind}_{rate}_{ms}"].update(val_scores(predict(m, kind, Wv, rate, cfg), yv)); log(kind, rate, ms, META[f"{kind}_{rate}_{ms}"])
    for k in list(_D):
        if k[0] == rate: del _D[k]
json.dump(META, open("results/stage2_fair_meta.json", "w"), indent=1)

cnt, hist = [], []
for seed in PR.EVAL_SEEDS:
    outs, _ = ES.inject_all(test, seed); d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz"); ser, row = d["series"], d["row"]; p1 = d["cutoff_p"]
    for rate in RATES:
        idx = [i for i, s in enumerate(outs) if int(s.sampling_min.iloc[0]) == rate]
        for wm in sorted({BEST[f"{k}_{rate}"]["window"] for k in ("xgb", "cnn", "gru")}):
            Ws, Ls, Pid, S1 = [], [], [], []
            for i in idx:
                W, lab, v = S2.series_windows(outs[i], rate, wm); m_ = ser == i; s1 = np.full(len(lab), np.nan, np.float32); s1[row[m_]] = p1[m_]
                k = v & ~np.isnan(s1); Ws.append(W[k]); Ls.append(lab[k]); S1.append(s1[k]); Pid.append(np.full(k.sum(), str(outs[i].patient_id.iloc[0])))
            W, y, s1, pid = np.concatenate(Ws), np.concatenate(Ls), np.concatenate(S1), np.concatenate(Pid)
            unc = -np.abs(s1 - THR1); subsets = {"all": np.ones(len(y), bool)}
            for R in ESC:
                subsets[f"esc_unc_{R}"] = unc >= np.quantile(unc, 1 - R / 100); subsets[f"esc_score_{R}"] = s1 >= np.quantile(s1, 1 - R / 100)
            cat = np.where(y == 0, 0, np.where(y == DRIFT, 2, 1))
            if wm == min(BEST[f"{k}_{rate}"]["window"] for k in ("xgb", "cnn", "gru")):
                h = pd.DataFrame(dict(pid=pid, cat=cat, b=np.digitize(s1, BINS) - 1)).groupby(["pid", "cat", "b"]).size().reset_index(name="n"); hist.append(h.assign(model="stage1", mseed=0, rate=rate, seed=seed))
            for kind in ("xgb", "cnn", "gru"):
                cfg = BEST[f"{kind}_{rate}"]
                if cfg["window"] != wm: continue
                for ms in MSEEDS:
                    P = predict(MODELS[(kind, rate, ms)], kind, W, rate, cfg); pr = P.argmax(1); an = 1 - P[:, 0]
                    for sn, msk in subsets.items():
                        df = pd.DataFrame(dict(pid=pid[msk], t=y[msk], anom=pr[msk] > 0, tok=pr[msk] == y[msk], cok=S2.CLS[pr[msk]] == S2.CLS[y[msk]]))
                        g = df.groupby(["pid", "t"]).agg(n=("t", "size"), n_pred_anom=("anom", "sum"), n_type_ok=("tok", "sum"), n_class_ok=("cok", "sum")).reset_index()
                        cnt.append(g.assign(model=kind, mseed=ms, subset=sn, rate=rate))
                    h = pd.DataFrame(dict(pid=pid, cat=cat, b=np.digitize(an, BINS) - 1)).groupby(["pid", "cat", "b"]).size().reset_index(name="n"); hist.append(h.assign(model=kind, mseed=ms, rate=rate, seed=seed))
    log("test seed", seed, "done")
C = pd.concat(cnt).groupby(["model", "mseed", "rate", "subset", "pid", "t"], as_index=False)[["n", "n_pred_anom", "n_type_ok", "n_class_ok"]].sum(); C.to_csv("results/stage2_fair_counts.csv.gz", index=False)
H = pd.concat(hist).groupby(["model", "mseed", "rate", "pid", "cat", "b"], as_index=False).n.sum(); H.to_csv("results/stage2_fair_hist.csv.gz", index=False)
log("saved", len(C), len(H))
