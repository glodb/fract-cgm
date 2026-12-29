"""Device plan Step 3 (main venv): choose the fixed golden subset of the TEST split (injection seed 1), write raw readings, Python float features
(27 unscaled + 27 scaled), float scores and the dropout-timeout flags, and export the constants the C code needs
(forecaster weights, scaler, rate limits) to firmware/main/stage1_params.h. No retraining. Fixed seed. Greedy cover of event types, both sampling rates."""
import sys, json, hashlib
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E
SEED = 1
cfg = json.load(open("results/stage1_config.json")); sm = torch.load("results/stage1_models.pt", weights_only=False)["cutoff"]
fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; 
tj = json.load(open("results/device_timeout.json"))["timeout_min"]
nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
mu, sd = np.array(cfg["scaler_mu"]), np.array(cfg["scaler_sd"]); ALL = F.ALL_COLS + Fc.FC_COLS + Fc.FCL_COLS; ix = sm["cols"]
COLS = F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS; assert [ALL[i] for i in ix] == COLS and len(COLS) == 27
net = M.TinyMLP(27, 1); net.load_state_dict(sm["states"][0]); net.eval()
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
outs, evs = ES.inject_all(test, SEED)
TY = lambda e: set(e["type"]) if len(e) and "type" in e else set()
# greedy cover (fixed order, ties -> lowest index): prefer series that add the most uncovered types; need both rates
types = sorted(set().union(*[TY(e) for e in evs])); chosen, covered = [], set()
cand = [i for i in range(len(outs)) if len(outs[i]) <= 2700]
while covered != set(types):
    best = max(cand, key=lambda i: (len(TY(evs[i]) - covered), -i))
    if not len(TY(evs[best]) - covered): break
    chosen.append(best); covered |= TY(evs[best]); cand.remove(best)
for r in (5, 15):
    if not any(int(outs[i].sampling_min.iloc[0]) == r for i in chosen):
        chosen.append(next(i for i in cand if int(outs[i].sampling_min.iloc[0]) == r and len(evs[i]) == 0 or (int(outs[i].sampling_min.iloc[0]) == r)))
# one clean-ish series per rate (no events) for false alarm behaviour
for r in (5, 15):
    c = [i for i in range(len(outs)) if int(outs[i].sampling_min.iloc[0]) == r and len(evs[i]) == 0 and len(outs[i]) <= 2700 and i not in chosen]
    if c: chosen.append(c[0])
chosen = sorted(set(chosen)); print("chosen series", chosen, "types covered", sorted(covered), "of", types)
sel = [outs[i] for i in chosen]; sev = [evs[i] for i in chosen]
feats = F.build_features(sel, kf, lim); fcs = Fc.features(sel, nets)
rows, blobs, G = [], [], {}
for k, (i, s, e, f, c) in enumerate(zip(chosen, sel, sev, feats, fcs)):
    step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy().astype("datetime64[s]")
    assert (ts.astype("int64") % 60 == 0).all(), "timestamps must be whole minutes"
    tmin = ((ts - ts[0]).astype("int64") // 60).astype(np.int64)
    X = pd.concat([f, c], axis=1)[COLS].to_numpy(np.float64); Xs = np.clip(np.nan_to_num((X - mu[ix]) / sd[ix], nan=0.0), -6, 6).astype(np.float32)
    with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(Xs)).squeeze(1)).numpy()
    g = s.glucose_obs.to_numpy(float); T = {5: 60.0, 15: 30.0}[step]
    to = E.timeout_alarm(s, timeout_min=float(tj[str(step)]))
    G[f"s{k}_t"] = tmin; G[f"s{k}_g"] = g; G[f"s{k}_X"] = X; G[f"s{k}_Xs"] = Xs; G[f"s{k}_p"] = p; G[f"s{k}_to"] = to.astype(np.uint8); G[f"s{k}_step"] = np.array(step)
    G[f"s{k}_y"] = (s.event_id.to_numpy() >= 0).astype(np.uint8)
    rows.append(dict(golden_id=k, test_series_index=i, dataset=s.dataset.iloc[0], patient_id=s.patient_id.iloc[0], step_min=step, n_rows=len(s), n_missing=int(np.isnan(g).sum()),
                     start=str(s.timestamp.iloc[0]), end=str(s.timestamp.iloc[-1]), event_types=";".join(sorted(TY(e))), n_events=len(e), inj_seed=SEED))
    blobs.append((step, tmin, g))
np.savez_compressed("data/interim/golden/golden_py.npz", **G, n_series=len(chosen), cols=np.array(COLS))
pd.DataFrame(rows).to_csv("results/device/golden_set.csv", index=False); print(pd.DataFrame(rows).drop(columns=["start", "end"]).to_string(index=False))
# compact binary: per series: u32 step, u32 n; then n x (i32 t_min, f32 g)
import struct
with open("firmware/data/golden_raw.bin", "wb") as fh:
    fh.write(struct.pack("<I", len(blobs)))
    for step, tmin, g in blobs:
        fh.write(struct.pack("<II", step, len(tmin)))
        for t_, g_ in zip(tmin, g): fh.write(struct.pack("<if", int(t_), float(g_)))
print("golden_raw.bin bytes", len(open("firmware/data/golden_raw.bin", "rb").read()), "readings", sum(len(b[1]) for b in blobs))
# ---- constants header
def arr(name, a_, t="float"): return f"static const {t} {name}[{len(a_)}] = {{" + ", ".join(f"{float(v):.9g}f" for v in a_) + "};\n"
h = "// GENERATED by scripts/make_golden.py from results/*.pt and results/stage1_config.json. Do not edit.\n#pragma once\n"
h += arr("S1_MU", mu[ix]) + arr("S1_SD", sd[ix])
h += f"static const float S1_RATE_LIMIT_5 = {lim[5]:.9g}f, S1_RATE_LIMIT_15 = {lim[15]:.9g}f;\nstatic const float S1_TIMEOUT_MIN_5 = {float(tj['5'])}f, S1_TIMEOUT_MIN_15 = {float(tj['15'])}f;\n"
for st in (5, 15):
    sdict = nets[st].state_dict(); ks = list(sdict)
    for j, k in enumerate(ks): h += arr(f"FC{st}_{k.replace('.', '_')}", sdict[k].numpy().ravel())
h += "// layout: net_{0,2,4}_{weight,bias} = Linear(n_in,16), Linear(16,8), Linear(8,1); weight row-major [out][in]\n"
open("firmware/main/stage1_params.h", "w").write(h); print({st: sum(v.numel() for v in nets[st].state_dict().values()) for st in (5, 15)}, "forecaster params")
print("timeout used:", tj)
