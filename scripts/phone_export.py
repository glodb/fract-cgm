"""Phone stage: export (1) the model file for the phone program (stage-1 float network + scaler, the saved V2 XGBoost filter as arrays, the screener and four cascade thresholds),
(2) golden-set message streams (9 bytes per reading, see phone_cli/MESSAGE.md) and (3) the PC reference decisions on the same rows, from the locked code (src/cascade.py functions, V2 filter).
Reads only: results/stage1_models.pt, stage1_config.json, final_thresholds.json, timefix/e28_filter_V2.json, data/interim/golden/golden_py.npz, results/device/golden_board_B.csv.
Writes only results/phone/ (model.bin, stream_s*.bin, pc_reference.csv, export_check.json). Nothing is tuned. The golden set is the one already used for the board (test persons' stored rows)."""
import sys, json, struct, hashlib
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, xgboost as xgb
from src import cascade as C, stage2 as S2
O = "results/phone/"
cfg = json.load(open("results/stage1_config.json")); sm = torch.load("results/stage1_models.pt", weights_only=False)["cutoff"]; ix = sm["cols"]
MU, SD = np.array(cfg["scaler_mu"])[ix].astype(np.float32), np.array(cfg["scaler_sd"])[ix].astype(np.float32); st = sm["states"][0]
ft = json.load(open("results/final_thresholds.json")); THR_S = np.float32(ft["THR_S"]); OPS = [0.1, 0.2, 0.3, 0.5]; THR = np.array([ft["thresholds"]["cascade"][str(t)] for t in OPS], np.float32)
V2 = xgb.XGBClassifier(); V2.load_model("results/timefix/e28_filter_V2.json"); J = json.load(open("results/timefix/e28_filter_V2.json"))["learner"]
base = float(J["learner_model_param"]["base_score"].strip("[]")); base_margin = float(np.log(base / (1 - base))); trees = J["gradient_booster"]["model"]["trees"]; assert len(trees) == 500
b = bytearray(b"PHM1"); b += struct.pack("<I", 1); b += MU.tobytes() + SD.tobytes()
for k in ("hidden.0", "hidden.1", "out"): b += st[k + ".weight"].numpy().astype(np.float32).tobytes() + st[k + ".bias"].numpy().astype(np.float32).tobytes()
b += struct.pack("<f", float(THR_S)) + THR.tobytes() + struct.pack("<fI", base_margin, len(trees))
for t in trees:
    n = int(t["tree_param"]["num_nodes"]); left = np.array(t["left_children"], np.int32); right = np.array(t["right_children"], np.int32); feat = np.array(t["split_indices"], np.int32); cond = np.array(t["split_conditions"], np.float32); dl = np.array(t["default_left"], np.uint8)
    assert len(left) == n; b += struct.pack("<I", n) + left.tobytes() + right.tobytes() + feat.tobytes() + cond.tobytes() + dl.tobytes()
open(O + "model.bin", "wb").write(bytes(b))
# ---- python re-implementation of the tree walk == xgboost (check the export)
def walk(x):
    m = base_margin
    for t in trees:
        i = 0; L, R, F_, Cd, D = t["left_children"], t["right_children"], t["split_indices"], np.float32(1) * np.array(t["split_conditions"], np.float32), t["default_left"]
        while L[i] != -1:
            v = x[F_[i]]; i = (L[i] if D[i] else R[i]) if np.isnan(v) else (L[i] if v < Cd[i] else R[i])
        m += float(Cd[i])
    return 1 / (1 + np.exp(-m))
# ---- golden series: stream + PC reference
G = np.load("data/interim/golden/golden_py.npz"); B = pd.read_csv("results/device/golden_board_B.csv"); rows = []; chk = dict(series=[])
for k in range(int(G["n_series"])):
    step = int(G[f"s{k}_step"]); g = G[f"s{k}_g"].astype(np.float64); X = G[f"s{k}_X"].astype(np.float32); p = G[f"s{k}_p"].astype(np.float32); n = len(g); valid = ~np.isnan(g)
    qb = B[B.golden_id == k].sort_values("row"); assert len(qb) == n; board_flag = (qb.q_out.values >= int(np.ceil(np.log(THR_S / (1 - THR_S)) / 0.05040757358074188 + (-3) - 1e-9))) & valid   # int8 level -50 (results/device/e20_export.json)
    fr = pd.DataFrame(X, columns=G["cols"]); rule = fr[C.RULES].to_numpy().max(1) > 0
    s = pd.DataFrame(dict(glucose_obs=g, sampling_min=step, label_type="normal", event_id=-1)); R = dict(step=step, X=X, p=p, rule=rule, valid=valid, rel=C.rel_feats(s, step), ctx=C.ctx_feats(p, rule, valid, step), extra=None)
    pipe = C.Pipe(list(G["cols"]), np.zeros(27), np.ones(27), None, None, None, None)
    sel = [np.flatnonzero((p >= THR_S) & valid)]; Xf, ser, row = pipe.rows_matrix([s], [R], sel); assert Xf.shape[1] == 95
    np.savez(O + f"pc_features_s{k}.npz", row=row, X=Xf)
    sc = V2.predict_proba(Xf)[:, 1]; fs = np.full(n, np.nan, np.float32); fs[row] = sc
    walk_diff = max(abs(walk(Xf[i]) - sc[i]) for i in range(0, len(Xf), 17)); chk["series"].append(dict(k=k, step=step, rows=n, valid=int(valid.sum()), screened_pc=int(len(row)), board_flag=int(board_flag.sum()), walk_vs_xgboost_max_abs=float(walk_diff)))
    out = dict(golden_id=k, row=np.arange(n), step=step, valid=valid, p_pc=p, pc_screened=(p >= THR_S) & valid, board_flag=board_flag, f_pc=fs)
    for o, t in zip(OPS, THR):
        passed = np.zeros(n, bool); passed[row] = sc >= t; out[f"pc_pass_{o}"] = passed; pers = np.zeros(n, bool); pers[1:] = passed[1:] & passed[:-1]; out[f"pc_alarm_{o}"] = pers   # persistence = this and the previous row both pass
    rows.append(pd.DataFrame(out))
    gu = np.where(valid, np.round(g * 10), 65535).astype(np.uint16); assert np.all(np.abs(g[valid] * 10 - np.round(g[valid] * 10)) < 1e-3) and gu[valid].max() < 65535
    fz = np.clip(np.nan_to_num(X[:, 5], nan=0), 0, 65535).astype(np.uint16); sv = np.clip(np.nan_to_num(X[:, 6], nan=0), 0, 65535).astype(np.uint16); assert np.all(fz == np.nan_to_num(X[:, 5])) and np.all(sv == np.nan_to_num(X[:, 6]))
    with open(O + f"stream_s{k}.bin", "wb") as f:
        f.write(bytes([step]))
        for i in range(n): f.write(struct.pack("<HHBHH", i, int(gu[i]), int(board_flag[i]), int(fz[i]), int(sv[i])))
pd.concat(rows).to_csv(O + "pc_reference.csv", index=False)
chk["model_bin_bytes"] = len(b); chk["model_sha256"] = hashlib.sha256(bytes(b)).hexdigest(); chk["V2_sha256"] = hashlib.sha256(open("results/timefix/e28_filter_V2.json", "rb").read()).hexdigest(); chk["base_margin"] = base_margin
chk["history_rows_full_26h"] = {str(k): int(max(0, int(G[f"s{k}_g"].shape[0]) - (313 if int(G[f"s{k}_step"]) == 5 else 105))) for k in range(int(G["n_series"]))}
json.dump(chk, open(O + "export_check.json", "w"), indent=1); print(json.dumps(chk, indent=1))
