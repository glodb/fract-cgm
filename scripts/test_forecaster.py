"""Quick gate: does a tiny network forecast the next reading better than the Kalman filter (and than simple references)?
Clean data only (no injected events), same test samples for every method, patient-level bootstrap CIs.
Methods: persistence, linear extrapolation, Kalman one-step prediction (fitted on clean train), linear AR (least squares),
tiny MLP forecaster. Metric: RMSE and MAE in mg/dL; difference vs Kalman with 95% CI."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from src import evalset as ES, baselines as B, protocol as PR, forecaster as Fc

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
ld = lambda part, n, seed: ES.load_series(ES.pick_persons(a, SP, part, n, seed), a, SP, part, PR.MAX_DAYS)
train, val, test = ld("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), ld("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), ld("test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED)
gcol = lambda s: s.glucose_mgdl.where(~s.is_gap).to_numpy(float)
rows, params = [], {}
for step in (5, 15):
    sel = lambda L: [s for s in L if int(s.sampling_min.iloc[0]) == step]
    tr, va, te = sel(train), sel(val), sel(test)
    kf = B.fit_kalman(tr, step)
    def samples(L):
        out = []
        for s in L:
            g = gcol(s); X, y, idx = Fc.make_samples(g, s.timestamp.to_numpy(), step); out.append((X, y, idx, g))
        return out
    S_tr, S_va, S_te = samples(tr), samples(va), samples(te)
    Xtr = np.concatenate([x[0] for x in S_tr]); ytr = np.concatenate([x[1] for x in S_tr])
    Xva = np.concatenate([x[0] for x in S_va]); yva = np.concatenate([x[1] for x in S_va])
    print(f"{step} min: train samples {len(Xtr)}, val {len(Xva)}, test {sum(len(x[1]) for x in S_te)}", flush=True)
    net = Fc.train_forecaster(Xtr, ytr, Xva, yva); params[step] = net.n_params()
    # linear AR reference (least squares on the same inputs)
    A = np.c_[Xtr, np.ones(len(Xtr))]; w = np.linalg.lstsq(A, ytr, rcond=None)[0]
    # Kalman one-step predictions on the clean test series (same filter, full history)
    vals = [gcol(s) for s in te]; t0 = [(s.timestamp - s.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 60 for s in te]
    Y, TT = B._stack(vals, t0); _, _, PRED = B.kalman_batch(Y, TT, kf["q"], kf["r"], return_pred=True)
    for i, (s, (X, y, idx, g)) in enumerate(zip(te, S_te)):
        if len(y) == 0: continue
        truth = g[idx]; last = X[:, -1] * 100; prev = last - X[:, -2] * Fc.SCALE * -1 if False else None
        prev2 = (X[:, -2] * Fc.SCALE) + last                   # g[t-2]
        pred = {"persistence": last, "linear_extrapolation": 2 * last - prev2,
                "kalman": PRED[i, idx], "linear_AR": last + np.c_[X, np.ones(len(X))] @ w * Fc.SCALE, "tiny_mlp": Fc.forecast(net, X)}
        ok = np.isfinite(pred["kalman"])
        for m, p in pred.items():
            e = (p - truth)[ok]
            rows.append(dict(step=step, pid=str(s.patient_id.iloc[0]), method=m, n=int(ok.sum()), sse=float((e ** 2).sum()), sae=float(np.abs(e).sum())))
R = pd.DataFrame(rows); R.to_csv("results/forecaster_per_series.csv", index=False)
rng = np.random.default_rng(PR.BOOT_SEED); out = []
for step, g in R.groupby("step"):
    pids = g.pid.unique(); P = {m: gg.groupby("pid")[["n", "sse", "sae"]].sum().reindex(pids) for m, gg in g.groupby("method")}
    rm = lambda m, pick: np.sqrt(P[m].loc[pick, "sse"].sum() / P[m].loc[pick, "n"].sum()); ma = lambda m, pick: P[m].loc[pick, "sae"].sum() / P[m].loc[pick, "n"].sum()
    bs = [rng.choice(pids, len(pids)) for _ in range(PR.BOOT_N)]
    for m in P:
        r = [rm(m, b) for b in bs]; d = [rm(m, b) - rm("kalman", b) for b in bs]; am = [ma(m, b) for b in bs]
        out.append(dict(sampling_min=step, method=m, n_samples=int(P[m].n.sum()), rmse=rm(m, pids), rmse_lo=np.percentile(r, 2.5), rmse_hi=np.percentile(r, 97.5),
                        mae=ma(m, pids), mae_lo=np.percentile(am, 2.5), mae_hi=np.percentile(am, 97.5),
                        rmse_minus_kalman=rm(m, pids) - rm("kalman", pids), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5), params=params[step] if m == "tiny_mlp" else np.nan))
O = pd.DataFrame(out); O.to_csv("results/forecaster_test.csv", index=False); pd.set_option("display.width", 250); print(O.round(3).to_string())
