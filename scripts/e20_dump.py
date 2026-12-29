"""E20 step 1 (main venv): rebuild the scaled 29-input matrices of the DEPLOYED stage-1 classifier from the saved model files
(no retraining) for: calibration subset of training rows, validation (inj seed 200), test (seeds 1-10), and check that the float
PyTorch scores reproduce the scores saved by run_stage1.py. Writes data/interim/e20/{calib,val,test_seedN}.npz and the float weights
data/interim/e20/weights.npz (for the TF venv)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc
cfg = json.load(open("results/stage1_config.json")); sm = torch.load("results/stage1_models.pt", weights_only=False)["cutoff"]
fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]
nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
mu, sd = np.array(cfg["scaler_mu"]), np.array(cfg["scaler_sd"]); ALL = F.ALL_COLS + Fc.FC_COLS + Fc.FCL_COLS
ix = sm["cols"]; assert [ALL[i] for i in ix] == F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS and "hour_sin" not in [ALL[i] for i in ix]
net = M.TinyMLP(len(ix), 1); net.load_state_dict(sm["states"][0]); net.eval()
sdict = {k: v.numpy() for k, v in net.state_dict().items()}
np.savez("data/interim/e20/weights.npz", **sdict, mu=mu[ix], sd=sd[ix], thr=cfg["thresholds"]["cutoff"], cols=np.array([ALL[i] for i in ix]))
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick): return ES.load_series(ES.pick_persons(a, SP, role, n, pick), a, SP, role, PR.MAX_DAYS)
def scaled(outs):
    feats = F.build_features(outs, kf, lim); fcs = Fc.features(outs, nets); Xs = []
    for s, f, c in zip(outs, feats, fcs):
        X = pd.concat([f, c], axis=1)[F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS].to_numpy(np.float64)
        Xs.append(np.clip(np.nan_to_num((X - mu[ix]) / sd[ix], nan=0.0), -6, 6).astype(np.float32))
    return Xs
def pack(outs, path, ref=None):
    Xs = scaled(outs); ms = [~np.isnan(s.glucose_obs.to_numpy(float)) for s in outs]
    X = np.concatenate([x[m] for x, m in zip(Xs, ms)]); y = np.concatenate([(s.event_id.to_numpy() >= 0)[m] for s, m in zip(outs, ms)])
    ser = np.concatenate([np.full(m.sum(), i) for i, m in enumerate(ms)]); row = np.concatenate([np.flatnonzero(m) for m in ms])
    with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(X)).squeeze(1)).numpy()
    if ref is not None:
        r = np.load(ref); ok = (r["series"] == ser).all() and (r["row"] == row).all(); d = np.abs(r["cutoff_p"] - p).max()
        print(path, "rows", len(X), "same rows as saved:", ok, "max |p - saved p|:", d, flush=True)
    np.savez_compressed(path, X=X, y=y, series=ser, row=row, p_float=p)
train = load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED); val = load("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED); test = load("test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED)
tr = ES.inject_all(train, PR.NN_TRAIN_INJ_SEEDS[0])[0]; Xs = scaled(tr); rng = np.random.default_rng(0)
X = np.concatenate([x[~np.isnan(s.glucose_obs.to_numpy(float))] for x, s in zip(Xs, tr)]); X = X[rng.choice(len(X), 20000, replace=False)]
np.savez_compressed("data/interim/e20/calib.npz", X=X); print("calib", X.shape)
pack(ES.inject_all(val, PR.NN_VAL_INJ_SEED)[0], "data/interim/e20/val.npz", "data/interim/stage1_val_series_preds.npz" if False else None)
for sd_ in PR.EVAL_SEEDS: pack(ES.inject_all(test, sd_)[0], f"data/interim/e20/test_seed{sd_}.npz", f"data/interim/stage1_test_preds_seed{sd_}.npz")
