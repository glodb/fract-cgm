"""E30 autoencoder baselines (unsupervised edge detectors). Input = the window stage 1 sees (last 120 min on the native grid, N = 120/step readings), no clock, no rule features:
(N-1) glucose values relative to the LAST reading (/50, as in the stage-1 forecaster), the last reading's level (/100), and N missing flags. Missing readings -> relative value 0, flag 1.
Dense autoencoder, ReLU, one net per sampling rate: small = in-14-6-14-in (about 1.6 k parameters at 5 min), large = in-64-24-64-in (about 9.4 k). Trained ONLY on clean windows of training persons
(no injected events), early stopping on the reconstruction loss of clean windows of other persons. Score per reading = mean squared reconstruction error of its window (rows whose own reading is missing: 0)."""
from __future__ import annotations
import numpy as np, pandas as pd, torch, torch.nn as nn

W_MIN = 120; HIDDEN = {"small": (14, 6), "large": (64, 24)}


def windows(g: np.ndarray, step: int):
    N = W_MIN // step; pad = np.r_[np.full(N - 1, np.nan), g]; W = np.lib.stride_tricks.sliding_window_view(pad, N); miss = np.isnan(W); last = W[:, -1]
    rel = np.where(miss, 0.0, (W - last[:, None]) / 50.0)[:, :-1]
    X = np.concatenate([rel, np.nan_to_num(last / 100.0)[:, None], miss.astype(np.float64)], 1).astype(np.float32); return X, ~np.isnan(last)


def make_net(d: int, kind: str):
    h1, h2 = HIDDEN[kind]; return nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d))


def _clean_windows(series, step, cap, rng):
    Xs = []
    for s in series:
        if int(s.sampling_min.iloc[0]) != step: continue
        X, ok = windows(s.glucose_mgdl.where(~s.is_gap).to_numpy(float), step); Xs.append(X[ok])
    X = np.concatenate(Xs); return X[rng.permutation(len(X))[:cap]]


class AE:
    def __init__(self, kind="small", seed=0):
        self.kind, self.seed, self.nets, self.info = kind, seed, {}, {}

    def fit(self, train_clean, val_clean, max_epochs=30, patience=3):
        for step in (5, 15):
            rng = np.random.default_rng(self.seed); X = _clean_windows(train_clean, step, 400_000, rng); Xv = torch.from_numpy(_clean_windows(val_clean, step, 100_000, rng)); d = X.shape[1]
            torch.manual_seed(self.seed); net = make_net(d, self.kind); opt = torch.optim.Adam(net.parameters(), lr=3e-3); Xt = torch.from_numpy(X); best, bad, state, ep_ = 1e9, 0, None, 0
            for ep in range(max_epochs):
                net.train(); perm = torch.from_numpy(rng.permutation(len(Xt)))
                for i in range(0, len(perm), 2048):
                    b = Xt[perm[i:i + 2048]]; opt.zero_grad(); nn.functional.mse_loss(net(b), b).backward(); opt.step()
                net.eval()
                with torch.no_grad(): v = float(nn.functional.mse_loss(net(Xv), Xv))
                if v < best - 1e-6: best, bad, state, ep_ = v, 0, {k: x.clone() for k, x in net.state_dict().items()}, ep
                else:
                    bad += 1
                    if bad >= patience: break
            net.load_state_dict(state); self.nets[step] = net.eval(); self.info[step] = dict(params=sum(p.numel() for p in net.parameters()), best_val_mse=best, best_epoch=ep_, n_train=len(X), n_val=len(Xv), d_in=d)
        return self

    def save(self, path): torch.save(dict(kind=self.kind, states={s: n.state_dict() for s, n in self.nets.items()}, info=self.info), path)

    @classmethod
    def load(cls, path):
        z = torch.load(path, weights_only=False); m = cls(z["kind"]); m.info = z["info"]
        for st, sd in z["states"].items():
            n = make_net(m.info[st]["d_in"], m.kind); n.load_state_dict(sd); m.nets[st] = n.eval()
        return m

    @torch.no_grad()
    def score(self, s: pd.DataFrame) -> np.ndarray:
        step = int(s.sampling_min.iloc[0]); X, ok = windows(s.glucose_obs.to_numpy(float), step); out = np.zeros(len(X), np.float32)
        if ok.any():
            Xt = torch.from_numpy(X[ok]); out[ok] = ((self.nets[step](Xt) - Xt) ** 2).mean(1).numpy()
        return out
