"""CGM-only baseline detectors. Each detector maps an observed series (glucose_obs, with NaN gaps) to a
boolean alarm per reading. All windows are defined in minutes, so they work at 5 and 15 min.

  kalman_chi2   : CGM-only Kalman filter (state = glucose, rate) + windowed chi-square test on the
                  normalised innovations. ADAPTED from Tosun et al. (their original needs a physiological model).
  cusum         : two-sided CUSUM on the same normalised innovations (standard sequential test).
  iforest       : Isolation Forest on window features (Idi et al. style, unsupervised, fit on clean data).
The Baysal et al. rule detector is NOT here yet (rule logic not available in the project folder).
"""
from __future__ import annotations
import numpy as np, pandas as pd

MAX_DT = 120.0   # minutes; a longer hole restarts the filter


# ------------------------------------------------------------- batched Kalman filter
def _stack(series_vals: list[np.ndarray], series_t: list[np.ndarray]):
    S, T = len(series_vals), max(len(v) for v in series_vals)
    Y = np.full((S, T), np.nan); TT = np.full((S, T), np.nan)
    for i, (v, t) in enumerate(zip(series_vals, series_t)):
        Y[i, :len(v)] = v; TT[i, :len(v)] = t
    return Y, TT


def kalman_batch(Y: np.ndarray, tmin: np.ndarray, q: float, r: float, return_pred: bool = False):
    """Constant-velocity Kalman filter run on all series at once (vectorised over series).
    Y (S x T) glucose with NaN = no reading; tmin (S x T) time in minutes. Returns normalised innovation z
    (NaN where no update) and the filtered rate (mg/dL/min)."""
    S, T = Y.shape
    z = np.full((S, T), np.nan); rate = np.full((S, T), np.nan); pred = np.full((S, T), np.nan)
    x = np.zeros((S, 2)); P = np.zeros((S, 2, 2)); init = np.zeros(S, bool); tprev = np.zeros(S)
    for k in range(T):
        y = Y[:, k]; t = tmin[:, k]; has = ~np.isnan(y)
        dt = np.where(init, t - tprev, 0.0)
        reset = has & (~init | (dt > MAX_DT))
        # predict (only meaningful for initialised filters)
        dtc = np.where(np.isnan(dt), 0, dt)
        xp = x.copy(); Pp = P.copy()
        xp[:, 0] = x[:, 0] + dtc * x[:, 1]
        a = P[:, 0, 0] + dtc * (P[:, 0, 1] + P[:, 1, 0]) + dtc ** 2 * P[:, 1, 1] + q * dtc ** 3 / 3
        b = P[:, 0, 1] + dtc * P[:, 1, 1] + q * dtc ** 2 / 2
        d = P[:, 1, 1] + q * dtc
        Pp[:, 0, 0], Pp[:, 0, 1], Pp[:, 1, 0], Pp[:, 1, 1] = a, b, b, d
        Sv = Pp[:, 0, 0] + r
        upd = has & ~reset
        inn = np.where(upd, y - xp[:, 0], 0.0)
        K0 = Pp[:, 0, 0] / Sv; K1 = Pp[:, 1, 0] / Sv
        xn = xp.copy(); xn[:, 0] += K0 * inn; xn[:, 1] += K1 * inn
        Pn = Pp.copy()
        Pn[:, 0, 0] = (1 - K0) * Pp[:, 0, 0]; Pn[:, 0, 1] = (1 - K0) * Pp[:, 0, 1]
        Pn[:, 1, 0] = Pp[:, 1, 0] - K1 * Pp[:, 0, 0]; Pn[:, 1, 1] = Pp[:, 1, 1] - K1 * Pp[:, 0, 1]
        # series with a reading: either update or (re)initialise; without a reading: predict only (init only)
        x = np.where(upd[:, None], xn, np.where((init & ~has)[:, None], xp, x))
        P = np.where(upd[:, None, None], Pn, np.where((init & ~has)[:, None, None], Pp, P))
        if reset.any():
            x[reset] = np.stack([y[reset], np.zeros(reset.sum())], 1)
            P[reset] = np.array([[r, 0.0], [0.0, 1.0]])
        z[:, k] = np.where(upd, inn / np.sqrt(Sv), np.nan)
        pred[:, k] = np.where(upd, xp[:, 0], np.nan)           # one-step-ahead forecast (mg/dL) made BEFORE seeing y
        rate[:, k] = np.where(has, x[:, 1], np.nan)
        tprev = np.where(has | ~init, np.where(has, t, tprev), tprev)
        init = init | has
    return (z, rate, pred) if return_pred else (z, rate)


def fit_kalman(series: list[pd.DataFrame], step: int, col="glucose_mgdl"):
    """Fit (q, r) on CLEAN training series of one sampling rate: r from second differences, then q so that
    mean(z^2) = 1 on the training data."""
    vals = [s[col].to_numpy(float) for s in series]
    d2 = np.concatenate([np.diff(v, 2) for v in vals if len(v) > 3])
    d2 = d2[~np.isnan(d2)]
    r = float(max(np.var(d2) / 6.0, 1.0))
    Y, TT = _stack(vals, [np.arange(len(v)) * float(step) for v in vals])

    def msq(q):
        z, _ = kalman_batch(Y, TT, q, r)
        return float(np.nanmean(z ** 2))
    lo, hi = np.log(1e-6), np.log(1e2)
    for _ in range(18):                         # bisection on log q (msq decreases with q)
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if msq(np.exp(mid)) > 1 else (lo, mid)
    return dict(q=float(np.exp(0.5 * (lo + hi))), r=r, step=step)


def innovations(series: list[pd.DataFrame], kf: dict, col="glucose_obs"):
    vals = [s[col].to_numpy(float) for s in series]
    t0 = [(s.timestamp - s.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 60 for s in series]
    Y, TT = _stack(vals, t0)
    z, rate = kalman_batch(Y, TT, kf["q"], kf["r"])
    return [z[i, :len(v)] for i, v in enumerate(vals)], [rate[i, :len(v)] for i, v in enumerate(vals)]


# ------------------------------------------------------------- detectors on z
def chi2_table(nmax: int, p: float) -> np.ndarray:
    from scipy.stats import chi2
    return np.concatenate([[np.inf], chi2.ppf(p, np.arange(1, nmax + 1))])


def kalman_chi2(z: np.ndarray, step: int, window_min=60, p=0.999) -> np.ndarray:
    """Alarm when the sum of squared normalised innovations over the trailing window exceeds the chi-square
    quantile with as many dof as there are readings in it."""
    w = max(1, int(round(window_min / step)))
    s = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)).rolling(w, min_periods=1).sum().to_numpy()
    n = pd.Series((~np.isnan(z)).astype(float)).rolling(w, min_periods=1).sum().to_numpy().astype(int)
    return s > chi2_table(w, p)[n]


def cusum(z: np.ndarray, k=0.5, h=5.0) -> np.ndarray:
    """Two-sided CUSUM on standardised innovations; restarts after each alarm."""
    hi = lo = 0.0; out = np.zeros(len(z), bool)
    for i, v in enumerate(z):
        if np.isnan(v):
            continue
        hi = max(0.0, hi + v - k); lo = max(0.0, lo - v - k)
        if hi > h or lo > h:
            out[i] = True; hi = lo = 0.0
    return out


# ------------------------------------------------------------- Isolation Forest
def window_features(g: np.ndarray, step: int) -> pd.DataFrame:
    s = pd.Series(g); f = {}
    f["g"] = s
    for W in (30, 120):
        w = max(2, int(round(W / step)))
        r = s.rolling(w, min_periods=2)
        f[f"mean{W}"], f[f"std{W}"], f[f"min{W}"], f[f"max{W}"] = r.mean(), r.std(), r.min(), r.max()
        f[f"slope{W}"] = (s - s.shift(w - 1)) / ((w - 1) * step)
    w60 = max(2, int(round(60 / step)))
    f["maxjump60"] = s.diff().abs().rolling(w60, min_periods=1).max()
    f["miss60"] = s.isna().astype(float).rolling(w60, min_periods=1).mean()
    same = (s.diff() == 0).astype(float)
    run = same.groupby((same == 0).cumsum()).cumsum()
    f["frozen_run_min"] = run * step
    return pd.DataFrame(f)


def features_for(series: list[pd.DataFrame], col: str, step: int) -> list[pd.DataFrame]:
    return [window_features(s[col].to_numpy(float), step) for s in series]


class IForest:
    def __init__(self, step: int, fp_rate=0.005, seed=0, n_estimators=100):
        from sklearn.ensemble import IsolationForest
        self.step, self.fp_rate = step, fp_rate
        self.m = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, clean_series: list[pd.DataFrame]):
        X = pd.concat(features_for(clean_series, "glucose_mgdl", self.step))
        X = X.fillna(X.median()); self.med = X.median()
        X = X.sample(min(len(X), 300_000), random_state=0)
        self.m.fit(X.to_numpy())
        self.thr = float(np.quantile(-self.m.score_samples(X.to_numpy()), 1 - self.fp_rate))
        return self

    def alarms(self, series: list[pd.DataFrame], col="glucose_obs"):
        out = []
        for F in features_for(series, col, self.step):
            X = F.fillna(self.med).to_numpy()
            out.append(-self.m.score_samples(X) > self.thr)
        return out
