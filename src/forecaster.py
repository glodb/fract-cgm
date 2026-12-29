"""Tiny next-reading forecaster for stage 1. History = the last HIST_MIN minutes of CONSECUTIVE valid readings
(12 at 5 min, 4 at 15 min); target = next reading. Input: history relative to its last value (/SCALE) + last level.
Output: predicted change from the last reading."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn

HIST_MIN = 60
SCALE = 50.0


def n_hist(step: int) -> int:
    return HIST_MIN // step


def make_samples(g: np.ndarray, ts: np.ndarray, step: int):
    """Rows t with a complete regular history g[t-N:t] and a valid g[t]. Returns (X, y, idx) with
    X = [ (g[t-N:t-1]-g[t-1])/SCALE , g[t-1]/100 ], y = (g[t]-g[t-1])/SCALE."""
    N = n_hist(step)
    if len(g) <= N:
        return np.zeros((0, N)), np.zeros(0), np.zeros(0, int)
    W = np.lib.stride_tricks.sliding_window_view(g, N + 1)               # row j = g[j : j+N+1], target = last
    T = np.lib.stride_tricks.sliding_window_view(ts.astype("datetime64[m]").astype("int64"), N + 1)
    ok = np.isfinite(W).all(1) & ((T[:, -1] - T[:, 0]) == N * step)
    W = W[ok]; idx = np.flatnonzero(ok) + N
    last = W[:, N - 1]
    X = np.concatenate([(W[:, :N - 1] - last[:, None]) / SCALE, last[:, None] / 100.0], 1).astype(np.float32)
    y = ((W[:, N] - last) / SCALE).astype(np.float32)
    return X, y, idx


class Forecaster(nn.Module):
    def __init__(self, n_in: int, h1=16, h2=8):
        super().__init__(); self.net = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))
    def forward(self, x): return self.net(x).squeeze(1)
    def n_params(self): return sum(p.numel() for p in self.parameters())


class CNNForecaster(nn.Module):
    """Two 1-D convolutions over the history (deltas to the last reading), then a small dense head with the last level.
    Converts to int8 TFLite as CONV_2D/RESHAPE/FULLY_CONNECTED (ops that esp-tflite-micro supports)."""
    def __init__(self, n_in: int, ch=6, hid=8):
        super().__init__(); L = n_in - 1
        self.c1 = nn.Conv1d(1, ch, 3, padding=1); self.c2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.head = nn.Sequential(nn.Linear(ch * L + 1, hid), nn.ReLU(), nn.Linear(hid, 1))
    def forward(self, x):
        h = torch.relu(self.c1(x[:, :-1].unsqueeze(1))); h = torch.relu(self.c2(h))
        return self.head(torch.cat([h.flatten(1), x[:, -1:]], 1)).squeeze(1)
    def n_params(self): return sum(p.numel() for p in self.parameters())


class CNNGRUForecaster(nn.Module):
    """1-D convolution -> GRU(8) over the history -> dense head with the last level. The GRU must be UNROLLED for TFLite Micro."""
    def __init__(self, n_in: int, ch=8, hid=8):
        super().__init__()
        self.c1 = nn.Conv1d(1, ch, 3, padding=1); self.gru = nn.GRU(ch, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid + 1, 8), nn.ReLU(), nn.Linear(8, 1))
    def forward(self, x):
        h = torch.relu(self.c1(x[:, :-1].unsqueeze(1))).transpose(1, 2)        # (B, L, ch)
        _, last = self.gru(h)
        return self.head(torch.cat([last[0], x[:, -1:]], 1)).squeeze(1)
    def n_params(self): return sum(p.numel() for p in self.parameters())


def make_net(arch: str, n_in: int):
    return {"mlp": Forecaster, "cnn": CNNForecaster, "cnn_gru": CNNGRUForecaster}[arch](n_in)


class LinearForecaster(nn.Module):
    """Same inputs/outputs as Forecaster but a single linear layer (n_in weights + 1 bias), fitted by least squares."""
    def __init__(self, n_in: int):
        super().__init__(); self.lin = nn.Linear(n_in, 1)
    def forward(self, x): return self.lin(x).squeeze(1)
    def n_params(self): return sum(p.numel() for p in self.parameters())


def fit_linear(Xtr, ytr):
    m = LinearForecaster(Xtr.shape[1]); A = np.c_[Xtr, np.ones(len(Xtr))].astype(np.float64)
    w = np.linalg.lstsq(A, ytr.astype(np.float64), rcond=None)[0]
    with torch.no_grad():
        m.lin.weight.copy_(torch.from_numpy(w[:-1][None].astype(np.float32))); m.lin.bias.copy_(torch.tensor([float(w[-1])]))
    return m.eval()


def train_forecaster(Xtr, ytr, Xva, yva, seed=0, epochs=15, bs=2048, lr=3e-3, patience=3, arch="mlp"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = make_net(arch, Xtr.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt, yt, Xv, yv = map(torch.from_numpy, (Xtr, ytr, Xva, yva)); best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        m.train(); perm = rng.permutation(len(Xt))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; opt.zero_grad(); loss = nn.functional.huber_loss(m(Xt[b]), yt[b], delta=0.2); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = float(nn.functional.mse_loss(m(Xv), yv))
        if v < best - 1e-7: best, bad, state = v, 0, {k: x.clone() for k, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); return m.eval()


def forecast(m: Forecaster, X: np.ndarray) -> np.ndarray:
    """Predicted NEXT reading in mg/dL."""
    with torch.no_grad():
        d = m(torch.from_numpy(X)).numpy()
    return X[:, -1] * 100.0 + d * SCALE


FC_COLS = ["fc_res", "fc_absmax60", "fc_mean60", "fc_ok"]
FCL_COLS = [c + "_lin" for c in FC_COLS]      # same features from the LINEAR forecaster


def fit_forecasters(train_clean, val_clean, gcol, seed=0, kind="mlp"):
    """One tiny net per sampling rate, trained on CLEAN train series (no injected events)."""
    nets = {}
    for step in (5, 15):
        def smp(L):
            out = [make_samples(gcol(s), s.timestamp.to_numpy(), step) for s in L if int(s.sampling_min.iloc[0]) == step]
            return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        (Xt, yt), (Xv, yv) = smp(train_clean), smp(val_clean)
        nets[step] = fit_linear(Xt, yt) if kind == "linear" else train_forecaster(Xt, yt, Xv, yv, seed=seed, arch=kind)
    return nets


def features(series_list, nets, suffix=""):
    """Causal forecast-residual features on the OBSERVED (possibly attacked) stream, one frame per series.
    fc_res = (observed - forecast)/10 mg/dL (0 when no complete history), fc_absmax60 = max |fc_res| over the last 60 min,
    fc_mean60 = mean fc_res over the last 60 min (signed), fc_ok = 1 if a forecast was available."""
    import pandas as pd
    out = []
    for s in series_list:
        step = int(s.sampling_min.iloc[0]); g = s.glucose_obs.to_numpy(float); n = len(g)
        X, y, idx = make_samples(g, s.timestamp.to_numpy(), step)
        res = np.zeros(n); ok = np.zeros(n)
        if len(idx):
            res[idx] = np.clip((g[idx] - forecast(nets[step], X)) / 10.0, -10, 10); ok[idx] = 1.0
        w = max(2, 60 // step)
        cnt = pd.Series(ok).rolling(w, min_periods=1).sum().clip(lower=1)
        out.append(pd.DataFrame({"fc_res": res, "fc_absmax60": pd.Series(np.abs(res)).rolling(w, min_periods=1).max().to_numpy(),
                                 "fc_mean60": (pd.Series(res).rolling(w, min_periods=1).sum() / cnt).to_numpy(), "fc_ok": ok}).rename(columns=lambda c: c + suffix).astype(np.float32))
    return out
