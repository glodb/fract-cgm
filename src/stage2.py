"""Stage 2 (phone): classify a LONG window (default 6 hours, defined by time, built separately for the native 5-min and 15-min rates)
as normal / fault / attack and one of 12 types (hypo masking in two versions). Three learners are compared: XGBoost on hand-made window features, a 1D-CNN and a GRU on the raw window.
Nothing is resampled: a 5-min window has 72 readings, a 15-min window 24 (rows of the clean series are on the native time grid, gaps are NaN rows).
Label of a window = label of its LAST reading (the reading being judged); windows whose last reading is missing are not scored (as in stage 1)."""
from __future__ import annotations
import numpy as np, pandas as pd

WINDOW_MIN = 360
TYPES = ["normal", "pisa", "frozen", "dropout", "noise_spike", "drift", "bias", "ramp", "replay", "delay", "stealthy_meal", "hypo_masking", "hypo_masking_naive"]
FAULTS = {"pisa", "frozen", "dropout", "noise_spike", "drift"}
CLS = np.array([0] + [1 if t in FAULTS else 2 for t in TYPES[1:]])          # 0 normal, 1 fault, 2 attack
TIX = {t: i for i, t in enumerate(TYPES)}


def n_win(step: int, window_min: int = WINDOW_MIN) -> int:
    return window_min // step


def series_windows(s: pd.DataFrame, step: int, window_min: int = WINDOW_MIN):
    """All windows of one series: array (n_rows, n_win) of observed glucose (NaN = missing), padded with NaN before the start;
    labels (type index per row) and valid mask (last reading present)."""
    n = n_win(step, window_min); g = s.glucose_obs.to_numpy(np.float32); N = len(g)
    pad = np.concatenate([np.full(n - 1, np.nan, np.float32), g])
    idx = np.arange(N)[:, None] + np.arange(n)[None, :]
    W = pad[idx]
    lab = np.array([TIX.get(t, 0) for t in s.label_type.to_numpy()], np.int64)
    lab[s.event_id.to_numpy() < 0] = 0
    return W, lab, ~np.isnan(g)


def raw_channels(W: np.ndarray, enc: str = "abs") -> np.ndarray:
    """(n, T) -> (n, C, T). enc='abs' (3 channels): scaled glucose, first difference, missing flag. Missing -> 0 with flag 1.
    enc='rel' (4 channels): glucose relative to the LAST reading (the one being judged), first difference, missing flag, and the
    absolute level of the last reading as a constant channel (so the network sees shape and level separately)."""
    miss = np.isnan(W)
    d = np.zeros(W.shape, np.float32); d[:, 1:] = np.where(miss[:, 1:] | miss[:, :-1], 0.0, (W[:, 1:] - W[:, :-1]) / 20.0)
    if enc == "abs":
        g = np.where(miss, 0.0, (W - 120.0) / 60.0).astype(np.float32); return np.stack([g, d, miss.astype(np.float32)], 1)
    last = W[:, -1:]; g = np.where(miss, 0.0, (W - last) / 50.0).astype(np.float32)
    lvl = np.broadcast_to(np.nan_to_num((last - 120.0) / 60.0), W.shape).astype(np.float32)
    return np.stack([g, d, miss.astype(np.float32), lvl], 1)


def features(W: np.ndarray, step: int) -> np.ndarray:
    """Hand-made features for the tree model (same information as the raw window, summarised at several time scales)."""
    n = W.shape[1]; out = []; last = W[:, -1:]
    for hrs in tuple(h for h in (1, 3, 6, 12, 24) if h * 60 <= n * step):
        k = min(n, max(2, int(round(hrs * 60 / step)))); X = W[:, -k:]
        with np.errstate(all="ignore"):
            mean, sd = np.nanmean(X, 1), np.nanstd(X, 1); mn, mx = np.nanmin(X, 1), np.nanmax(X, 1)
            first = np.nanmean(X[:, :max(1, k // 6)], 1)
            d = np.abs(np.diff(X, axis=1))
            out += [mean, sd, mn, mx, mx - mn, (last[:, 0] - first) / (hrs * 60), np.isnan(X).mean(1), np.nanmax(d, 1), np.nanmean(d, 1), (np.nan_to_num(d, nan=1.0) == 0).mean(1),
                    last[:, 0] - mean]
    d1 = np.diff(W, axis=1); zero = np.nan_to_num(d1, nan=1.0) == 0
    run = np.zeros(len(W)); alive = np.ones(len(W), bool)
    for j in range(zero.shape[1] - 1, -1, -1):
        alive &= zero[:, j]; run += alive
    out += [run * step, last[:, 0]]
    for lag_min in (15, 30, 60, 120):
        lag = max(1, lag_min // step); out.append(last[:, 0] - W[:, -1 - lag])
    # second difference energy (noise) and sign changes in the last 2 h
    k = max(4, 120 // step); dd = np.diff(W[:, -k:], 2, axis=1)
    with np.errstate(all="ignore"):
        out += [np.nanmean(np.abs(dd), 1), np.nanmax(np.abs(dd), 1)]
    return np.stack(out, 1).astype(np.float32)
