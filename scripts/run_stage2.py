"""Stage 2 (phone): 12-way window classifier (normal + 11 types) on 6-hour windows, built per native rate (5 min: 72 readings, 15 min: 24).
Three learners: XGBoost (hand-made features), 1D-CNN and GRU (raw window: glucose, first difference, missing flag).
Same persons and injection seeds as every other stage: train persons (seeds 100, 101), validation persons (seed 200) for early stopping and the
learner comparison, test persons (seeds 1-10). Evaluation:
  'all'        = stage 2 on EVERY test window (the 'stage 2 alone' baseline)
  'esc_unc_R'  = only the R% (10, 20, 30) of windows stage 1 is least sure about (closest to its alert threshold) -> what the cascade would send
  'esc_score_R'= only the R% of windows with the highest stage-1 score (plain-score escalation)
Per person and true type we store counts (n windows, predicted anomalous, type correct, class fault/attack correct) so that every
metric gets patient-level bootstrap CIs (scripts/summarise_stage2.py).  Usage: python scripts/run_stage2.py"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, torch.nn as nn
import xgboost as xgb
from src import evalset as ES, protocol as PR, stage2 as S2

torch.set_num_threads(4); t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
a_ = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
train = ES.load_series(ES.pick_persons(a_, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a_, SP, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a_, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a_, SP, "val", PR.MAX_DAYS)
test = ES.load_series(ES.pick_persons(a_, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a_, SP, "test", PR.MAX_DAYS)
THR1 = json.load(open("results/stage1_config.json"))["thresholds"]["cutoff"]
RATES = (5, 15); ESC = (10, 20, 30); NT = len(S2.TYPES)
rng = np.random.default_rng(0)

def build(series, seeds, pn, pe, rate):
    Ws, Ls = [], []
    for sd in seeds:
        outs, _ = ES.inject_all([s for s in series if int(s.sampling_min.iloc[0]) == rate], sd)
        for s in outs:
            W, lab, v = S2.series_windows(s, rate); keep = v & (rng.random(len(lab)) < np.where(lab > 0, pe, pn))
            Ws.append(W[keep]); Ls.append(lab[keep])
    return np.concatenate(Ws), np.concatenate(Ls)

# ---------------------------------------------------------------- models
class CNN(nn.Module):
    def __init__(s, T):
        super().__init__(); s.c1 = nn.Conv1d(3, 24, 5, padding=2); s.c2 = nn.Conv1d(24, 32, 5, stride=2, padding=2); s.c3 = nn.Conv1d(32, 32, 3, stride=2, padding=1)
        s.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, NT))
    def forward(s, x):
        h = torch.relu(s.c3(torch.relu(s.c2(torch.relu(s.c1(x)))))); return s.fc(torch.cat([h.mean(2), h.amax(2)], 1))
class GRU(nn.Module):
    def __init__(s, T):
        super().__init__(); s.g = nn.GRU(3, 32, batch_first=True); s.fc = nn.Linear(32, NT)
    def forward(s, x): return s.fc(s.g(x.transpose(1, 2))[1][0])
nparams = lambda m: sum(p.numel() for p in m.parameters())

def class_weights(y):
    c = np.bincount(y, minlength=NT).astype(float) + 1; w = (c.max() / c) ** 0.5; return w / w[y].mean()

def train_nn(kind, Wtr, ytr, Wva, yva, T):
    torch.manual_seed(0); m = (CNN if kind == "cnn" else GRU)(T); opt = torch.optim.Adam(m.parameters(), 2e-3)
    c = np.bincount(ytr, minlength=NT) + 1; cw = torch.tensor(np.sqrt(c.max() / c), dtype=torch.float32)
    lf = nn.CrossEntropyLoss(weight=cw); Xtr = torch.from_numpy(S2.raw_channels(Wtr)); Ytr = torch.from_numpy(ytr); Xva = torch.from_numpy(S2.raw_channels(Wva)); Yva = torch.from_numpy(yva)
    best, bs, bad = 1e9, None, 0
    for ep in range(14):
        m.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; opt.zero_grad(); lf(m(Xtr[b]), Ytr[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = float(np.mean([lf(m(Xva[i:i + 4096]), Yva[i:i + 4096]).item() for i in range(0, len(Xva), 4096)]))
        if vl < best - 1e-4: best, bs, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 3: break
    m.load_state_dict(bs); m.eval(); return m, best, ep + 1

def predict(model, kind, W, step):
    if kind == "xgb":
        P = np.zeros((len(W), NT), np.float32); P[:, model.classes_full] = model.predict_proba(S2.features(W, step)); return P
    out = []
    with torch.no_grad():
        for i in range(0, len(W), 8192): out.append(torch.softmax(model(torch.from_numpy(S2.raw_channels(W[i:i + 8192]))), 1).numpy())
    return np.concatenate(out)

def macro_f1(y, p):
    f = []
    for c in range(1, NT):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        if (y == c).any(): f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))

MODELS, VALROWS, META = {}, [], {}
for rate in RATES:
    Wtr, ytr = build(train, PR.NN_TRAIN_INJ_SEEDS, 0.08 if rate == 5 else 0.25, 0.5 if rate == 5 else 1.0, rate)
    Wva, yva = build(val, (PR.NN_VAL_INJ_SEED,), 0.08 if rate == 5 else 0.25, 1.0, rate); T = S2.n_win(rate)
    log(f"rate {rate}: train windows {len(Wtr)} (anomalous {np.mean(ytr>0):.3f}), val {len(Wva)}; class counts train {np.bincount(ytr, minlength=NT).tolist()}")
    Ftr, Fva = S2.features(Wtr, rate), S2.features(Wva, rate)
    sw = class_weights(ytr)[ytr]
    mx = xgb.XGBClassifier(objective="multi:softprob", n_estimators=500, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=4,
                           early_stopping_rounds=25, eval_metric="mlogloss", random_state=0, num_class=NT)
    cls = np.unique(ytr); remap = {c: i for i, c in enumerate(cls)}; mx.set_params(num_class=len(cls)); mx.classes_full = cls     # xgboost needs contiguous labels (dropout windows do not exist: last reading missing)
    keepv = np.isin(yva, cls)
    mx.fit(Ftr, np.vectorize(remap.get)(ytr), sample_weight=sw, eval_set=[(Fva[keepv], np.vectorize(remap.get)(yva[keepv]))], verbose=False); META[f"xgb_{rate}"] = dict(trees=int(mx.best_iteration + 1))
    MODELS[("xgb", rate)] = mx; log("xgb done, trees", mx.best_iteration + 1)
    for kind in ("cnn", "gru"):
        m, bl, eps = train_nn(kind, Wtr, ytr, Wva, yva, T); MODELS[(kind, rate)] = m; META[f"{kind}_{rate}"] = dict(params=nparams(m), val_loss=bl, epochs=eps); log(kind, "done", META[f"{kind}_{rate}"])
    for kind in ("xgb", "cnn", "gru"):
        P = predict(MODELS[(kind, rate)], kind, Wva, rate); pr = P.argmax(1)
        VALROWS.append(dict(rate=rate, model=kind, n_val=len(yva), macro_f1=macro_f1(yva, pr), type_acc_on_anomalous=float((pr[yva > 0] == yva[yva > 0]).mean()),
                            class_acc_on_anomalous=float((S2.CLS[pr[yva > 0]] == S2.CLS[yva[yva > 0]]).mean()), normal_false_positive_rate=float((pr[yva == 0] > 0).mean())))
V = pd.DataFrame(VALROWS); V.to_csv("results/stage2_val_compare.csv", index=False); json.dump(META, open("results/stage2_meta.json", "w"), indent=1); print(V.round(3).to_string())

# ---------------------------------------------------------------- test: counts per person/type for 'all' and escalated subsets
cnt, hist = [], []
BINS = np.linspace(0, 1, 201)
for seed in PR.EVAL_SEEDS:
    outs, _ = ES.inject_all(test, seed); d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz"); ser, row = d["series"], d["row"]; p1 = d["cutoff_p"]
    for rate in RATES:
        idx = [i for i, s in enumerate(outs) if int(s.sampling_min.iloc[0]) == rate]
        Ws, Ls, Pid, S1 = [], [], [], []
        for i in idx:
            W, lab, v = S2.series_windows(outs[i], rate); m = ser == i; s1 = np.full(len(lab), np.nan, np.float32); s1[row[m]] = p1[m]
            k = v & ~np.isnan(s1); Ws.append(W[k]); Ls.append(lab[k]); S1.append(s1[k]); Pid.append(np.full(k.sum(), str(outs[i].patient_id.iloc[0])))
        W, y, s1, pid = np.concatenate(Ws), np.concatenate(Ls), np.concatenate(S1), np.concatenate(Pid)
        unc = -np.abs(s1 - THR1); subsets = {"all": np.ones(len(y), bool)}
        for R in ESC:
            subsets[f"esc_unc_{R}"] = unc >= np.quantile(unc, 1 - R / 100); subsets[f"esc_score_{R}"] = s1 >= np.quantile(s1, 1 - R / 100)
        for kind in ("xgb", "cnn", "gru"):
            P = predict(MODELS[(kind, rate)], kind, W, rate); pr = P.argmax(1); an = 1 - P[:, 0]
            for sn, msk in subsets.items():
                df = pd.DataFrame(dict(pid=pid[msk], t=y[msk], anom=pr[msk] > 0, tok=pr[msk] == y[msk], cok=S2.CLS[pr[msk]] == S2.CLS[y[msk]]))
                g = df.groupby(["pid", "t"]).agg(n=("t", "size"), n_pred_anom=("anom", "sum"), n_type_ok=("tok", "sum"), n_class_ok=("cok", "sum")).reset_index()
                cnt.append(g.assign(model=kind, subset=sn, rate=rate, seed=seed))
            h = pd.DataFrame(dict(pid=pid, pos=y > 0, b=np.digitize(an, BINS) - 1)).groupby(["pid", "pos", "b"]).size().reset_index(name="n")
            hist.append(h.assign(model=kind, rate=rate, seed=seed))
        if rate == 5 and kind == "gru": pass
    log("test seed", seed, "done")
C = pd.concat(cnt); C.to_csv("results/stage2_counts.csv.gz", index=False)
H = pd.concat(hist).groupby(["model", "rate", "pid", "pos", "b"]).n.sum().reset_index(); H.to_csv("results/stage2_score_hist.csv.gz", index=False)
log("saved counts", len(C))
