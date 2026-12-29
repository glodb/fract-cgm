"""Screener + stage-2 filter cascade (E28). Everything here is causal (past data only) and clock-free.
Pipe(cols, mu, sd, net, kf, lim, nets): per-series stage-1 score, rule flags, Kalman score and patient-relative / score-history features; rows_matrix builds the filter input for chosen rows.
Filter input columns: stage-1 inputs (raw) + stage-1 score + 12-h window features (src/stage2.py) + patient-relative features (past-only 24-h median/IQR of glucose)
+ step + score-history features (max/mean of the stage-1 score over the last 30/60/180 min, rule flags in the last 60 min) + patient-adaptive score features
(score minus the person's past-only 24-h median, past-only 24-h 90th percentile)."""
from __future__ import annotations
import numpy as np, pandas as pd, torch
from scipy.stats import chi2
from . import stage1_features as F, forecaster as Fc, evaluate as E, stage2 as S2

WIN_MIN = 720; RULES = ["r_frozen", "r_range", "r_rate", "r_pisa"]
REL = ["rel_g", "rel_mean60", "rel_min60", "rel_max60", "med24", "iqr24"]
CTX = ["p_max30", "p_max60", "p_mean60", "p_max180", "rule_cnt60", "p_med24", "p_dev24", "p_q90_24"]
WN = S2.features(np.zeros((2, S2.n_win(5, WIN_MIN)), np.float32) + 100, 5).shape[1]


def kal_score(z, step, window_min=60):
    w = max(1, int(round(window_min / step))); s = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)).rolling(w, min_periods=1).sum().to_numpy()
    n = pd.Series((~np.isnan(z)).astype(float)).rolling(w, min_periods=1).sum().to_numpy().astype(int); out = np.full(len(z), np.nan); ok = n > 0
    out[ok] = -chi2.logsf(s[ok], n[ok]); return np.minimum(out, 1e4)


def rel_feats(s, step):
    g = pd.Series(s.glucose_obs.to_numpy(float)); w = 1440 // step; past = g.shift(1); r = past.rolling(w, min_periods=max(4, w // 4))
    med, q1, q3 = r.median(), r.quantile(0.25), r.quantile(0.75); iqr = (q3 - q1).clip(lower=5.0); k = max(2, 60 // step); m = g.rolling(k, min_periods=1)
    return np.stack([((g - med) / iqr), ((m.mean() - med) / iqr), ((m.min() - med) / iqr), ((m.max() - med) / iqr), med, iqr], 1).astype(np.float32)


def ctx_feats(p, rule, valid, step):
    pm = pd.Series(np.where(valid, p, np.nan)); k = lambda m: max(1, m // step); w = 1440 // step
    c = [pm.rolling(k(30), min_periods=1).max(), pm.rolling(k(60), min_periods=1).max(), pm.rolling(k(60), min_periods=1).mean(), pm.rolling(k(180), min_periods=1).max(),
         pd.Series(rule.astype(float)).rolling(k(60), min_periods=1).sum()]
    past = pm.shift(1).rolling(w, min_periods=max(4, w // 4)); med, q90 = past.median(), past.quantile(0.9)
    return np.stack(c + [med, pm - med, q90], 1).astype(np.float32)


EXTRA = ["replay_mad90", "d24", "d48", "dm60_24", "dmax60", "dmin60", "dmax180", "dmin180", "min60_vs_p5_7d", "min180", "min24h", "cnt_70_80_180", "g_vs_med7d"]


def extra_feats(s, step):
    """Features aimed at the attack types the first cascade missed. All are causal (past data only) and RELATIVE (no clock value).
    replay_mad90: smallest mean absolute difference between the last 90 min and any earlier 90-min stretch of the past 24 h (a replayed segment is an exact copy);
    d24/d48/dm60_24: glucose (or its 60-min mean) minus the same point 24 h / 48 h earlier; dmax/dmin: position inside the last 60/180 min range (compression dips, masked lows);
    min60_vs_p5_7d: lowest reading of the last hour minus the person's past-only 5th percentile over 7 days; min180/min24h; count of readings 70-80 in 3 h; g minus past 7-day median."""
    g = pd.Series(s.glucose_obs.to_numpy(float)); n = len(g); L = max(3, 90 // step); K = min(n - 1, 1440 // step); mn = np.full(n, np.nan); ga = g.to_numpy()
    for k in range(L, K + 1):
        a = np.abs(ga - np.r_[np.full(k, np.nan), ga[:-k]]); r = pd.Series(a).rolling(L, min_periods=L).mean().to_numpy(); mn = np.fmin(mn, r)
    r24, r48 = 1440 // step, 2880 // step; sm = g.rolling(7, center=True, min_periods=3).mean(); w60 = max(2, 60 // step); w180 = max(2, 180 // step); m60 = g.rolling(w60, min_periods=1).mean()
    w7 = 7 * 1440 // step; past = g.shift(1).rolling(w7, min_periods=max(10, w7 // 10))
    f = [mn, g - sm.shift(r24), g - sm.shift(r48), m60 - m60.shift(r24), g - g.rolling(w60, min_periods=1).max(), g - g.rolling(w60, min_periods=1).min(), g - g.rolling(w180, min_periods=1).max(),
         g - g.rolling(w180, min_periods=1).min(), g.rolling(w60, min_periods=1).min() - past.quantile(0.05), g.rolling(w180, min_periods=1).min(), g.shift(1).rolling(r24, min_periods=1).min(),
         ((g >= 70) & (g <= 80)).astype(float).rolling(w180, min_periods=1).sum(), g - past.median()]
    return np.stack(f, 1).astype(np.float32)


def persist(passed, ser, row):
    """alarm only where the previous row of the same series also passed"""
    out = np.zeros(len(passed), bool); key = set(zip(ser[passed].tolist(), row[passed].tolist()))
    for k in np.flatnonzero(passed):
        if (int(ser[k]), int(row[k]) - 1) in key: out[k] = True
    return out


class Pipe:
    def __init__(self, cols, mu, sd, net, kf, lim, nets, extra=False):
        self.extra = extra
        self.cols, self.mu, self.sd, self.net, self.kf, self.lim, self.nets = cols, np.asarray(mu), np.asarray(sd), net, kf, lim, nets
        self.names = list(cols) + ["p_stage1"] + [f"w{i}" for i in range(WN)] + REL + ["step_norm"] + CTX + (EXTRA if extra else [])

    def per_series(self, outs, evs):
        feats = F.build_features(outs, self.kf, self.lim); fcs = Fc.features(outs, self.nets); res = []
        for s, f, c, ev in zip(outs, feats, fcs, evs):
            step = int(s.sampling_min.iloc[0]); fr = pd.concat([f, c], axis=1); X = fr[self.cols].to_numpy(np.float64)
            Xs = np.clip(np.nan_to_num((X - self.mu) / self.sd, nan=0.0), -6, 6).astype(np.float32)
            with torch.no_grad(): p = torch.sigmoid(self.net(torch.from_numpy(Xs)).squeeze(1)).numpy()
            valid = ~np.isnan(s.glucose_obs.to_numpy(float)); ts = s.timestamp.to_numpy(); pos = np.zeros(len(s), bool); drift = np.zeros(len(s), bool)
            for e in ev.itertuples():
                a0, a1 = E.attribution_window(e); m = (ts >= a0) & (ts <= a1)
                if e.type == "drift": drift |= m
                else: pos |= m
            rule = fr[RULES].to_numpy().max(1) > 0
            res.append(dict(step=step, X=X.astype(np.float32), p=p, rule=rule, valid=valid, pos=pos, drift=drift, kal=kal_score(f.k_z.to_numpy(float), step),
                            rel=rel_feats(s, step), ctx=ctx_feats(p, rule, valid, step), extra=extra_feats(s, step) if self.extra else None))
        return res

    def rows_matrix(self, outs, R, sel):
        X, ser, row = [], [], []
        for i, (s, r) in enumerate(zip(outs, R)):
            idx = sel[i]
            if len(idx) == 0: continue
            st = r["step"]; W, _, _ = S2.series_windows(s, st, WIN_MIN); wf = S2.features(W[idx], st)
            X.append(np.concatenate([r["X"][idx], r["p"][idx, None], wf, r["rel"][idx], np.full((len(idx), 1), st / 15.0, np.float32), r["ctx"][idx]] + ([r["extra"][idx]] if self.extra else []), 1)); ser.append(np.full(len(idx), i)); row.append(idx)
        if not X: return np.zeros((0, len(self.names)), np.float32), np.zeros(0, int), np.zeros(0, int)
        return np.concatenate(X), np.concatenate(ser), np.concatenate(row)
