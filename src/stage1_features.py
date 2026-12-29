"""Stage-1 features for the ESP32-class detector. Everything is CAUSAL (uses only readings up to now) and windows are
defined in minutes, so the same code and the same model serve 5- and 15-min sensors.

Groups (for the 'remove rules / Kalman / tiny model' ablations):
  rules   : physical rules - sensor range, rate-of-change limit, frozen run, missing time, Baysal-style drop rule
  kalman  : normalised innovation of a constant-velocity Kalman filter, windowed chi-square statistic, CUSUM, filtered rate
  window  : trailing statistics over 30 and 120 min (mean/std/min/max/slope), max jump, missing fraction, time of day
Rows with a missing observation are NOT scored (the device knows the reading is missing); features of the last valid
state are carried forward so the next valid reading sees the gap through `since_valid_min` and `miss60`.
"""
from __future__ import annotations
import os
import numpy as np, pandas as pd
from . import baselines as B

RATE_QUANTILE = 0.999          # physical rate limit = this quantile of |rate| on CLEAN TRAIN data, per sampling rate
FROZEN_MIN = 30.0              # a run of identical values >= 30 min is a frozen-sensor flag
RANGE_LOW, RANGE_HIGH = 40.0, 400.0

RULE_COLS = ["r_range", "r_rate", "r_frozen", "r_pisa", "rate_abs", "frozen_run_min", "since_valid_min"]
KALMAN_COLS = ["k_z", "k_chi60", "k_cusum_hi", "k_cusum_lo", "k_rate", "k_innov"]
CLOCK_COLS = ["hour_sin", "hour_cos"]
USE_CLOCK = os.environ.get("STAGE1_CLOCK", "off") == "on"       # DEFAULT OFF since 2026-12-21 (E29): the clock adds nothing on uniform onsets and could learn the injector. 'on' reproduces the 29-input model.
WINDOW_COLS = (["g", "dev120", "maxjump60", "miss60", "valid60"] + (CLOCK_COLS if USE_CLOCK else []) + ["step_norm"]
               + [f"{s}{w}" for w in (30, 120) for s in ("mean", "std", "min", "max", "slope")])
ALL_COLS = RULE_COLS + KALMAN_COLS + WINDOW_COLS
GROUPS = {"rules": RULE_COLS, "kalman": KALMAN_COLS, "window": WINDOW_COLS}


def fit_rate_limits(clean_series: list[pd.DataFrame]) -> dict[int, float]:
    """Physical |rate| limit (mg/dL/min) per sampling rate from clean training data (no external citation needed)."""
    out = {}
    for step in (5, 15):
        r = []
        for s in clean_series:
            if int(s.sampling_min.iloc[0]) != step:
                continue
            g = s.glucose_mgdl.to_numpy(float)
            r.append(np.abs(np.diff(g)) / step)
        if r:
            r = np.concatenate(r); out[step] = float(np.nanquantile(r, RATE_QUANTILE))
    return out


def cusum_batch(Z: np.ndarray, k=0.5, cap=20.0):
    """Continuous two-sided CUSUM statistics (no reset), capped. Z: S x T with NaN = no update."""
    S, T = Z.shape; hi = np.zeros(S); lo = np.zeros(S)
    H = np.zeros((S, T)); L = np.zeros((S, T))
    for t in range(T):
        z = Z[:, t]; ok = ~np.isnan(z); zz = np.where(ok, z, 0.0)
        hi = np.where(ok, np.minimum(cap, np.maximum(0.0, hi + zz - k)), hi)
        lo = np.where(ok, np.minimum(cap, np.maximum(0.0, lo - zz - k)), lo)
        H[:, t], L[:, t] = hi, lo
    return H, L


def series_features(s: pd.DataFrame, z: np.ndarray, rate_k: np.ndarray, innov: np.ndarray, cus_hi, cus_lo,
                    rate_limit: float, step: int) -> pd.DataFrame:
    g = s.glucose_obs.to_numpy(float); n = len(g)
    valid = ~np.isnan(g)
    gs = pd.Series(g)
    gf = gs.ffill()                                                 # carried-forward value (what the device holds); no back-fill: the device cannot know a later reading
    t = (s.timestamp - s.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 60
    tv0 = pd.Series(np.where(valid, t, np.nan)).ffill()
    since = np.nan_to_num(t - tv0.shift(1).to_numpy(), nan=0.0)      # minutes since the previous valid reading
    f = {}
    # ---- rules
    prev = gs.where(valid).shift(1)                                 # previous raw value (NaN if previous missing)
    pv = pd.Series(np.where(valid, g, np.nan)).ffill()              # last valid value up to and including now
    prev_valid = pv.where(valid).shift(1).ffill()                   # last valid BEFORE now (device memory)
    tv = pd.Series(np.where(valid, t, np.nan)).ffill()
    tprev = tv.where(valid).shift(1).ffill()
    rate = ((gs - prev_valid) / (pd.Series(t) - tprev)).to_numpy()  # mg/dL/min over consecutive VALID readings
    rate_prev = pd.Series(rate).where(valid).shift(1).ffill().to_numpy()
    f["rate_abs"] = np.abs(rate) / max(rate_limit, 1e-6)            # normalised by the physical limit
    f["r_rate"] = (np.abs(rate) > rate_limit).astype(float)
    f["r_range"] = ((g <= RANGE_LOW) | (g >= RANGE_HIGH)).astype(float)
    same = (gs.diff() == 0) & valid & pd.Series(np.roll(valid, 1))
    run = same.astype(float).groupby((~same).cumsum()).cumsum().to_numpy() * step
    f["frozen_run_min"] = run
    f["r_frozen"] = (run >= FROZEN_MIN - step).astype(float)        # n identical readings span (n-1)*step
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_ok = (rate_prev > 0) | (rate / rate_prev > 1.5)
    f["r_pisa"] = ((rate < -2.0) & ratio_ok).astype(float)          # Baysal-style entry rule (trial g'in), stateless
    f["since_valid_min"] = since
    # ---- Kalman
    f["k_z"] = z; f["k_rate"] = rate_k; f["k_innov"] = innov
    zz = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)); cnt = pd.Series((~np.isnan(z)).astype(float))
    w60 = max(1, int(round(60 / step)))
    f["k_chi60"] = (zz.rolling(w60, min_periods=1).sum() / cnt.rolling(w60, min_periods=1).sum().clip(lower=1)).to_numpy()
    f["k_cusum_hi"], f["k_cusum_lo"] = cus_hi, cus_lo
    # ---- window statistics on the carried-forward series
    f["g"] = gf.to_numpy()
    for W in (30, 120):
        w = max(2, int(round(W / step))); r = gf.rolling(w, min_periods=2)
        f[f"mean{W}"], f[f"std{W}"], f[f"min{W}"], f[f"max{W}"] = r.mean().to_numpy(), r.std().to_numpy(), r.min().to_numpy(), r.max().to_numpy()
        f[f"slope{W}"] = ((gf - gf.shift(w - 1)) / ((w - 1) * step)).to_numpy()
    f["dev120"] = f["g"] - f["mean120"]
    w60b = max(2, int(round(60 / step)))
    f["maxjump60"] = gf.diff().abs().rolling(w60b, min_periods=1).max().to_numpy()
    f["miss60"] = pd.Series((~valid).astype(float)).rolling(w60b, min_periods=1).mean().to_numpy()
    f["valid60"] = pd.Series(valid.astype(float)).rolling(w60b, min_periods=1).sum().to_numpy() / w60b
    hod = (s.timestamp.dt.hour + s.timestamp.dt.minute / 60).to_numpy()
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)
    f["step_norm"] = np.full(n, step / 15.0)
    return pd.DataFrame(f)[ALL_COLS].astype(np.float32)


def build_features(series: list[pd.DataFrame], kf: dict[int, dict], rate_limits: dict[int, float]):
    """Features for a list of series (observed column `glucose_obs`). Series of different sampling rates are
    handled in separate batches. Returns a list of feature frames aligned with `series`."""
    out = [None] * len(series)
    for step in (5, 15):
        idx = [i for i, s in enumerate(series) if int(s.sampling_min.iloc[0]) == step]
        if not idx:
            continue
        sub = [series[i] for i in idx]
        Z, R = B.innovations(sub, kf[step], col="glucose_obs")
        vals = [s.glucose_obs.to_numpy(float) for s in sub]
        T = max(len(v) for v in vals)
        Zm = np.full((len(sub), T), np.nan)
        for i, z in enumerate(Z):
            Zm[i, :len(z)] = z
        H, L = cusum_batch(Zm)
        for j, i in enumerate(idx):
            n = len(vals[j])
            # raw innovation (mg/dL) = z * sqrt(S) is not kept by the batch filter; use z scaled by sqrt(r) as proxy
            innov = Z[j] * np.sqrt(kf[step]["r"])
            out[i] = series_features(series[i], Z[j], R[j], innov, H[j, :n], L[j, :n], rate_limits[step], step)
    return out


def labels_and_mask(s: pd.DataFrame, for_training: bool = False):
    """y = 1 inside any injected event window; mask = rows the device scores (valid observation).
    for_training=True additionally drops the rows of DRIFT events from training/validation loss: a multi-day drift starts
    at ~0 offset and looks normal for hours, so labelling every drift reading 'anomalous' only teaches the network to
    alarm on normal-looking data (this was hidden by the old any-alarm-in-window metric). Drift is evaluated separately."""
    y = (s.event_id.to_numpy() >= 0).astype(np.float32); m = ~np.isnan(s.glucose_obs.to_numpy(float))
    if for_training:
        m = m & (s.label_type.to_numpy() != "drift")
    return y, m


class Scaler:
    def fit(self, frames: list[pd.DataFrame]):
        X = pd.concat(frames).to_numpy(np.float64)
        self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0) + 1e-6
        return self

    def transform(self, F: pd.DataFrame) -> np.ndarray:
        X = (F.to_numpy(np.float64) - self.mu) / self.sd
        return np.clip(np.nan_to_num(X, nan=0.0), -6, 6).astype(np.float32)
