"""Validation-only exploration of why the stage-2 CNN/GRU were far worse than XGBoost in scripts/run_stage2.py (AUROC 0.59 vs 0.93).
Trains the 5-min CNN with different input encodings and epochs on the training persons and scores VALIDATION persons only (never test).
Usage: python scripts/tune_stage2_nn.py"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from src import evalset as ES, protocol as PR, stage2 as S2
torch.set_num_threads(4); t0 = time.time()
a_ = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT; rng = np.random.default_rng(0)
train = ES.load_series(ES.pick_persons(a_, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a_, SP, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a_, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a_, SP, "val", PR.MAX_DAYS)
def build(series, seeds, pn, pe):
    Ws, Ls = [], []
    for sd in seeds:
        outs, _ = ES.inject_all([s for s in series if int(s.sampling_min.iloc[0]) == 5], sd)
        for s in outs:
            W, lab, v = S2.series_windows(s, 5); k = v & (rng.random(len(lab)) < np.where(lab > 0, pe, pn)); Ws.append(W[k]); Ls.append(lab[k])
    return np.concatenate(Ws), np.concatenate(Ls)
Wtr, ytr = build(train, PR.NN_TRAIN_INJ_SEEDS, 0.08, 0.5); Wva, yva = build(val, (PR.NN_VAL_INJ_SEED,), 0.08, 1.0); NT = len(S2.TYPES)
def enc(W, mode):
    miss = np.isnan(W); last = np.nan_to_num(W[:, -1:], nan=120.0)
    if mode == "abs": return S2.raw_channels(W)
    g = np.where(miss, 0.0, (W - last) / 40.0).astype(np.float32)                        # relative to the last reading
    d = np.zeros_like(g); d[:, 1:] = np.where(miss[:, 1:] | miss[:, :-1], 0.0, (W[:, 1:] - W[:, :-1]) / 8.0)
    ab = np.where(miss, 0.0, (W - 120.0) / 60.0).astype(np.float32)
    return np.stack([g, d, miss.astype(np.float32), ab], 1)
class CNN(nn.Module):
    def __init__(s, cin, wide=32):
        super().__init__(); s.c1 = nn.Conv1d(cin, wide, 5, padding=2); s.c2 = nn.Conv1d(wide, wide, 5, stride=2, padding=2); s.c3 = nn.Conv1d(wide, wide, 3, stride=2, padding=1)
        s.fc = nn.Sequential(nn.Linear(2 * wide + 4, 48), nn.ReLU(), nn.Linear(48, NT))
    def forward(s, x):
        h = torch.relu(s.c3(torch.relu(s.c2(torch.relu(s.c1(x)))))); return s.fc(torch.cat([h.mean(2), h.amax(2), x[:, 0, -4:]], 1))
def run(mode, epochs, lr):
    torch.manual_seed(0); X = torch.from_numpy(enc(Wtr, mode)); Y = torch.from_numpy(ytr); Xv = torch.from_numpy(enc(Wva, mode)); m = CNN(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(X) + 255) // 256)); c = np.bincount(ytr, minlength=NT) + 1
    lf = nn.CrossEntropyLoss(weight=torch.tensor(np.sqrt(c.max() / c), dtype=torch.float32))
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; opt.zero_grad(); lf(m(X[b]), Y[b]).backward(); opt.step(); sched.step()
    m.eval()
    with torch.no_grad(): P = torch.softmax(torch.cat([m(Xv[i:i + 4096]) for i in range(0, len(Xv), 4096)]), 1).numpy()
    pr = P.argmax(1); an = yva > 0
    print(f"{mode:4s} ep{epochs:2d} lr{lr}: AUROC {roc_auc_score(an, 1 - P[:, 0]):.3f}  FP {np.mean(pr[~an] > 0):.3f}  type_acc(anomalous) {np.mean(pr[an] == yva[an]):.3f}  [{time.time()-t0:.0f}s]", flush=True)
for mode, ep, lr in (("abs", 30, 3e-3), ("rel", 30, 3e-3)): run(mode, ep, lr)
