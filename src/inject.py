"""Fault and attack injection (11 types) for one cleaned CGM series.

inject_series(df, seed) -> (out, events)
  out    : df + glucose_obs (what the detector sees), event_id (-1 clean), label_class, label_type
  events : one row per event: patient_id, device, start, end, class, type, parameters (JSON), event_id
Windows are defined in minutes and converted with the series' own sampling rate. Real gaps (NaN) stay NaN.
Fixed seed + patient id => reproducible. ~70% of patient-days are left clean.
"""
from __future__ import annotations
import json, zlib
import numpy as np
import pandas as pd
from . import inject_config as C

FAULTS = ["pisa", "frozen", "dropout", "noise_spike", "drift"]
ATTACKS = ["bias", "ramp", "replay", "delay", "stealthy_meal", "hypo_masking", "hypo_masking_naive"]   # 12 types: hypo masking in a realistic (shape-preserving) and a naive (plateau) version
ALL_TYPES = FAULTS + ATTACKS


import os as _os
# Onset-time fix (2026-12-21, confound found by scripts/check_timestamp_leak.py): events used to be forced to FIT INSIDE their calendar day and drift always began at 00:00,
# so late-evening onsets were almost absent and hour 0 was over-represented. With UNIFORM_ONSETS an event may run past midnight, its start is drawn uniformly over the
# rows of its day, and drift starts at a random row of its day. INJECT_UNIFORM=off reproduces the old library (archived results). Documented exceptions where the
# onset time follows a physiological or design coupling and is NOT uniform: pisa (night-weighted, Facchinetti), stealthy_meal (0-2 h after a meal), hypo_masking
# and hypo_masking_naive (real lows, which are more frequent at night).
COUPLED = ("pisa", "stealthy_meal", "hypo_masking", "hypo_masking_naive")      # onset coupled to night / meals / real lows by design
UNIFORM_ONSETS = _os.environ.get("INJECT_UNIFORM", "on") == "on"


class Ctx:
    """Mutable working state for one series."""
    def __init__(self, df: pd.DataFrame):
        self.ts = df.timestamp.to_numpy()
        self.true = df.glucose_mgdl.to_numpy(dtype=float)
        self.obs = self.true.copy()
        self.step = int(df.sampling_min.iloc[0])
        self.n = len(df)
        self.busy = np.zeros(self.n, bool)          # rows already inside an event
        self.event_id = np.full(self.n, -1, int)
        self.events: list[dict] = []
        self.pid = str(df.patient_id.iloc[0]); self.dev = str(df.device.iloc[0])
        self.day_end = self.n                       # first row after the day whose events are being drawn (onsets must lie before it)

    def k(self, minutes: float) -> int:
        return max(1, int(round(minutes / self.step)))

    def contiguous(self, i: int, j: int) -> bool:
        """rows i..j-1 form one unbroken run on the sampling grid."""
        if i < 0 or j > self.n or j - i < 1:
            return False
        span = (self.ts[j - 1] - self.ts[i]) / np.timedelta64(1, "m")
        return abs(span - (j - 1 - i) * self.step) < 0.5 * self.step

    def free(self, i: int, j: int) -> bool:
        return self.contiguous(i, j) and not self.busy[i:j].any()

    def add(self, typ: str, i: int, j: int, params: dict) -> None:
        eid = len(self.events)
        cls = "fault" if typ in FAULTS else "attack"
        self.busy[i:j] = True; self.event_id[i:j] = eid
        self.events.append(dict(event_id=eid, patient_id=self.pid, device=self.dev,
                                start=pd.Timestamp(self.ts[i]), end=pd.Timestamp(self.ts[j - 1]),
                                **{"class": cls}, type=typ, parameters=json.dumps(params, default=float)))

    def clip(self, i, j):
        lo, hi = C.GLUCOSE_CLIP
        seg = self.obs[i:j]
        self.obs[i:j] = np.where(np.isnan(seg), seg, np.clip(seg, lo, hi))


# ------------------------------------------------------------------ PISA
_TAU_TABLE = None


def _gamma_ppf(u, shape, scale):
    """Gamma quantile from a fixed-seed empirical table (avoids a scipy dependency)."""
    global _TAU_TABLE
    key = (shape, scale)
    if _TAU_TABLE is None or _TAU_TABLE[0] != key:
        x = np.sort(np.random.default_rng(12345).gamma(shape, scale, 2_000_000))
        _TAU_TABLE = (key, x)
    x = _TAU_TABLE[1]
    return float(x[min(int(u * len(x)), len(x) - 1)])


def draw_pisa(rng, cfg=C.PISA) -> dict:
    """Draw (P, D, tau) and direction. Mode 'facchinetti_secondary': correlated log-normal / gamma (Gaussian copula);
    mode 'fallback_ranges': uniform ranges from C.PISA_FALLBACK (each tagged with its source)."""
    up = bool(rng.random() < cfg["upward_share"])
    if cfg["param_source_mode"] == "fallback_ranges":
        f = C.PISA_FALLBACK
        A = rng.uniform(*f["depth_A_mgdl"]["range"]); D = rng.uniform(*f["duration_D_min"]["range"])
        tau = rng.uniform(*f["recovery_min"]["range"]) / 3.0 * cfg["tau_scale"]
        A *= cfg["depth_scale"]
        P = A / (1 - np.exp(-D / tau))
        src = {k: f[k]["source"] for k in ("depth_A_mgdl", "duration_D_min", "recovery_min")}
        return dict(P=float(P), D=float(D), tau=float(tau), A=float(A), direction="up" if up else "down",
                    param_source=f["source"], value_sources=src)
    from math import erf, sqrt
    ndtr = lambda v: 0.5 * (1 + erf(v / sqrt(2)))
    r = cfg["corr"]
    R = np.array([[1, r["P_D"], r["P_tau"]], [r["P_D"], 1, r["D_tau"]], [r["P_tau"], r["D_tau"], 1]])
    z = np.linalg.cholesky(R) @ rng.standard_normal(3)
    u = [ndtr(v) for v in z]
    P = np.exp(cfg["P_lognorm"][0] + cfg["P_lognorm"][1] * z[0]) * cfg["depth_scale"]
    D = np.exp(cfg["D_lognorm"][0] + cfg["D_lognorm"][1] * z[1])
    tau = _gamma_ppf(min(max(u[2], 1e-6), 1 - 1e-6), *cfg["tau_gamma"]) * cfg["tau_scale"]
    tau = max(tau, 1.0)
    return dict(P=float(P), D=float(D), tau=float(tau), A=float(P * (1 - np.exp(-D / tau))),
                direction="up" if up else "down", param_source=cfg["source"])


def pisa_curve(t_min: np.ndarray, P: float, D: float, tau: float) -> np.ndarray:
    """Response (<=0) of G(s) = -P/(1+tau s) to a rectangular pulse of length D starting at t=0."""
    t = np.asarray(t_min, float)
    rise = -P * (1 - np.exp(-np.clip(t, 0, D) / tau))
    return np.where(t < 0, 0.0, np.where(t <= D, rise, -P * (1 - np.exp(-D / tau)) * np.exp(-(t - D) / tau)))


def _night_weighted_start(ctx: Ctx, rng, lo: int, hi: int, length: int, cfg=C.PISA):
    hours = pd.DatetimeIndex(ctx.ts[lo:hi]).hour.to_numpy()
    w = np.where((hours >= cfg["night_hours"][0]) & (hours < cfg["night_hours"][1]),
                 cfg["p_sample_night"], cfg["p_sample_day"])
    w[max(0, len(w) - length):] = 0
    if w.sum() <= 0:
        return None
    return lo + int(rng.choice(len(w), p=w / w.sum()))


def inj_pisa(ctx: Ctx, rng, lo, hi):
    p = draw_pisa(rng)
    tail = 5 * p["tau"]                                  # until the filter has relaxed
    L = ctx.k(p["D"] + tail)
    i = _night_weighted_start(ctx, rng, lo, hi, L)
    if i is None or not ctx.free(i, i + L):
        return False
    t = np.arange(L) * ctx.step
    sign = 1.0 if p["direction"] == "up" else -1.0
    ctx.obs[i:i + L] += -sign * pisa_curve(t, p["P"], p["D"], p["tau"])   # pisa_curve is the (negative) attenuation
    ctx.clip(i, i + L)
    ctx.add("pisa", i, i + L, dict(p, tau_scale=C.PISA["tau_scale"], depth_scale=C.PISA["depth_scale"],
                                  upward_share=C.PISA["upward_share"], upward_share_source=C.PISA["upward_share_source"]))
    return True


# ------------------------------------------------------------------ other faults
def _pick(ctx, rng, lo, hi, L):
    if hi - lo < L:
        return None
    top = hi - L if not UNIFORM_ONSETS else min(ctx.day_end - 1, ctx.n - L)
    if top < lo:
        return None
    for _ in range(20):
        i = int(rng.integers(lo, top + 1))
        if ctx.free(i, i + L):
            return i
    return None


def inj_frozen(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.FROZEN_MIN)); L = ctx.k(d)
    i = _pick(ctx, rng, lo, hi, L)
    if i is None or np.isnan(ctx.true[i]):
        return False
    ctx.obs[i:i + L] = np.where(np.isnan(ctx.true[i:i + L]), np.nan, ctx.true[i])
    ctx.add("frozen", i, i + L, dict(duration_min=d, value=float(ctx.true[i])))
    return True


def inj_dropout(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.DROPOUT_MIN)); L = ctx.k(d)
    i = _pick(ctx, rng, lo, hi, L)
    if i is None:
        return False
    ctx.obs[i:i + L] = np.nan
    ctx.add("dropout", i, i + L, dict(duration_min=d))
    return True


def inj_noise_spike(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.NOISE["duration_min"])); L = ctx.k(d)
    i = _pick(ctx, rng, lo, hi, L)
    if i is None:
        return False
    if rng.random() < C.NOISE["p_spike_event"]:
        n = int(rng.integers(C.NOISE["spikes_per_event"][0], C.NOISE["spikes_per_event"][1] + 1))
        idx = i + rng.choice(L, size=min(n, L), replace=False)
        mags = rng.uniform(*C.NOISE["spike_mag"], size=len(idx)) * rng.choice([-1, 1], size=len(idx))
        ctx.obs[idx] += mags
        ctx.add("noise_spike", i, i + L, dict(kind="spikes", duration_min=d, magnitudes=mags.round(1).tolist()))
    else:
        sd = float(rng.uniform(*C.NOISE["sd"]))
        ctx.obs[i:i + L] += rng.normal(0, sd, L)
        ctx.add("noise_spike", i, i + L, dict(kind="noise_burst", duration_min=d, sd=sd))
    ctx.clip(i, i + L)
    return True


def inj_drift(ctx, rng, lo, hi, days_avail: int | None = None):
    """Slow multi-day multiplicative offset. `hi` is the end of the available run (may span days)."""
    days = float(rng.uniform(*C.DRIFT["days"]))
    L = min(ctx.k(days * 1440), hi - lo)
    if L < ctx.k(720):
        return False
    i = lo
    if UNIFORM_ONSETS:
        i = int(rng.integers(lo, max(lo + 1, ctx.day_end))); L = min(L, hi - i)
        if L < ctx.k(720):
            return False
    if not ctx.free(i, i + L):
        return False
    frac = float(rng.uniform(*C.DRIFT["frac"]))
    ramp = np.linspace(0, frac, L)
    sign = float(rng.choice([-1, 1]))
    ctx.obs[i:i + L] = ctx.obs[i:i + L] * (1 + sign * ramp)
    ctx.clip(i, i + L)
    ctx.add("drift", i, i + L, dict(frac_end=frac * sign, duration_days=L * ctx.step / 1440))
    return True


# ------------------------------------------------------------------ attacks
def inj_bias(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.BIAS["duration_min"])); L = ctx.k(d)
    i = _pick(ctx, rng, lo, hi, L)
    if i is None:
        return False
    b = float(rng.choice(C.BIAS["mag"]) * rng.choice([-1, 1]))
    ctx.obs[i:i + L] += b; ctx.clip(i, i + L)
    ctx.add("bias", i, i + L, dict(bias_mgdl=b, duration_min=d))
    return True


def inj_ramp(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.RAMP["duration_min"])); L = ctx.k(d)
    i = _pick(ctx, rng, lo, hi, L)
    if i is None:
        return False
    rate = float(rng.uniform(*C.RAMP["rate_per_min"]) * rng.choice([-1, 1]))
    ctx.obs[i:i + L] += rate * np.arange(L) * ctx.step; ctx.clip(i, i + L)
    ctx.add("ramp", i, i + L, dict(rate_mgdl_per_min=rate, duration_min=d))
    return True


def inj_replay(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.REPLAY["duration_min"])); L = ctx.k(d)
    back = ctx.k(float(rng.uniform(*C.REPLAY["min_lookback_min"])) + d)
    i = _pick(ctx, rng, max(lo, back), hi, L)
    if i is None or not ctx.contiguous(i - back, i - back + L):
        return False
    src = ctx.true[i - back:i - back + L]
    if np.isnan(src).any():
        return False
    ctx.obs[i:i + L] = src
    ctx.add("replay", i, i + L, dict(duration_min=d, replayed_from=str(pd.Timestamp(ctx.ts[i - back])),
                                    lookback_min=back * ctx.step))
    return True


def inj_delay(ctx, rng, lo, hi):
    d = float(rng.uniform(*C.DELAY["duration_min"])); L = ctx.k(d)
    s = float(rng.uniform(*C.DELAY["shift_min"])); ks = ctx.k(s)
    i = _pick(ctx, rng, max(lo, ks), hi, L)
    if i is None or not ctx.contiguous(i - ks, i + L):
        return False
    ctx.obs[i:i + L] = ctx.true[i - ks:i + L - ks]
    ctx.add("delay", i, i + L, dict(shift_min=ks * ctx.step, duration_min=d))
    return True


def meal_onsets(ctx: Ctx, lo: int, hi: int) -> list[int]:
    """Proxy for logged meals: a rise of >= rise_mgdl within within_min. Returns onset rows (local minima)."""
    m = C.STEALTH["meal_proxy"]; k = ctx.k(m["within_min"]); g = ctx.true
    out, i = [], lo
    while i < hi - k:
        if ctx.contiguous(i, i + k + 1) and not np.isnan(g[i:i + k + 1]).any() and g[i + k] - g[i] >= m["rise_mgdl"]:
            out.append(i); i += ctx.k(180)
        else:
            i += 1
    return out


def inj_stealthy_meal(ctx, rng, lo, hi):
    ons = meal_onsets(ctx, lo, hi)
    rng.shuffle(ons)
    for o in ons:
        a = ctx.k(float(rng.uniform(*C.STEALTH["after_meal_min"])))
        L = ctx.k(60 + rng.uniform(0, 60))
        i = o + a
        if i + L <= ctx.n and ctx.free(i, i + L):
            b = float(rng.uniform(*C.STEALTH["bias"]))
            ctx.obs[i:i + L] += b; ctx.clip(i, i + L)
            ctx.add("stealthy_meal", i, i + L,
                    dict(bias_mgdl=b, minutes_after_meal=a * ctx.step, meal_source="cgm_rise_proxy",
                         stage1_threshold_PLACEHOLDER=C.STEALTH["stage1_threshold_placeholder"]))
            return True
    return False


def inj_hypo_masking_naive(ctx, rng, lo, hi):
    """NAIVE masking: readings below the floor are clamped to it (max(true, floor)). The result is a flat run of identical readings that
    looks like a frozen sensor, so the physical frozen rule catches it. Kept next to the realistic version on purpose."""
    h = C.HYPO_MASK
    low = np.where(~np.isnan(ctx.true[lo:hi]) & (ctx.true[lo:hi] < h["low_below"]))[0] + lo
    if len(low) == 0:
        return False
    j0 = int(rng.choice(low))
    a = b = j0
    while a > lo and ctx.true[a - 1] < h["low_below"] + 10 and ctx.contiguous(a - 1, j0 + 1):
        a -= 1
    while b < hi - 1 and ctx.true[b + 1] < h["low_below"] + 10 and ctx.contiguous(j0, b + 2):
        b += 1
    m = ctx.k(h["margin_min"])
    a, b = max(lo, a - m), min(hi, b + 1 + m)
    if not ctx.free(a, b):
        return False
    floor = float(rng.uniform(*h["raised_to"]))
    ctx.obs[a:b] = np.where(np.isnan(ctx.true[a:b]), np.nan, np.maximum(ctx.true[a:b], floor))
    ctx.add("hypo_masking_naive", a, b, dict(raised_to=floor, min_true=float(np.nanmin(ctx.true[a:b]))))
    return True


def inj_hypo_masking(ctx, rng, lo, hi):
    """REALISTIC masking: the low segment is shifted up as a whole so that its lowest point reaches the floor, and the shift is ramped
    in and out over the margin. The natural wiggle of the glucose trace is kept (no plateau, no frozen-sensor signature)."""
    h = C.HYPO_MASK
    low = np.where(~np.isnan(ctx.true[lo:hi]) & (ctx.true[lo:hi] < h["low_below"]))[0] + lo
    if len(low) == 0:
        return False
    j0 = int(rng.choice(low)); a = b = j0
    while a > lo and ctx.true[a - 1] < h["low_below"] + 10 and ctx.contiguous(a - 1, j0 + 1):
        a -= 1
    while b < hi - 1 and ctx.true[b + 1] < h["low_below"] + 10 and ctx.contiguous(j0, b + 2):
        b += 1
    m = max(1, ctx.k(h["margin_min"]))
    a, b = max(lo, a - m), min(hi, b + 1 + m)
    if not ctx.free(a, b) or b - a <= 2 * m:
        return False
    floor = float(rng.uniform(*h["raised_to"]))
    delta = max(0.0, floor - float(np.nanmin(ctx.true[a:b])))
    w = np.ones(b - a); w[:m] = np.linspace(0, 1, m + 2)[1:-1]; w[-m:] = w[:m][::-1]
    ctx.obs[a:b] = np.where(np.isnan(ctx.true[a:b]), np.nan, ctx.true[a:b] + w * delta)
    ctx.add("hypo_masking", a, b, dict(raised_to=floor, shift=delta, min_true=float(np.nanmin(ctx.true[a:b]))))
    return True


INJECTORS = dict(pisa=inj_pisa, frozen=inj_frozen, dropout=inj_dropout, noise_spike=inj_noise_spike,
                 drift=inj_drift, bias=inj_bias, ramp=inj_ramp, replay=inj_replay, delay=inj_delay,
                 stealthy_meal=inj_stealthy_meal, hypo_masking=inj_hypo_masking, hypo_masking_naive=inj_hypo_masking_naive)


# ------------------------------------------------------------------ driver
# ---- sensor resolution: injected readings must look like readings of the same sensor. Real clean values are whole mg/dL (or multiples
# of 1.8 mg/dL = 0.1 mmol/L for the Shanghai data); un-rounded injected floats let any detector separate drift, ramp, compression,
# stealthy-meal, hypo-masking and noise events from normal data just by 'has decimals' (found 2026-12-21: a stage-2 XGBoost reached
# AUROC 0.925 with the decimals and 0.600 after rounding). QUANTISE=False (env INJECT_QUANTISE=0) reproduces the old behaviour.
import os as _os
QUANTISE = _os.environ.get("INJECT_QUANTISE", "1") != "0"


def native_resolution(clean: np.ndarray) -> float:
    """Reading resolution of a clean series in mg/dL: 1.0 (whole numbers), 1.8 (0.1 mmol/L steps), else 0.0 (unknown, do not round)."""
    v = clean[~np.isnan(clean)]
    if len(v) == 0:
        return 0.0
    for r in (1.0, 1.8):
        if np.mean(np.abs(v / r - np.round(v / r)) < 1e-4) > 0.97:
            return r
    return 0.0


def quantise_to_sensor(obs: np.ndarray, clean: np.ndarray) -> np.ndarray:
    r = native_resolution(clean)
    return obs if r == 0.0 else np.round(obs / r) * r


def inject_series(df: pd.DataFrame, seed: int = C.SEED, types: list[str] | None = None):
    """Inject into one (patient, device) series. ~70% of calendar days stay clean."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    ctx = Ctx(df)
    rng = np.random.default_rng([seed, zlib.crc32(f"{ctx.pid}|{ctx.dev}".encode())])
    types = list(types or ALL_TYPES)
    poisson = C.PISA["frequency_mode"] == "poisson" and "pisa" in types
    if poisson:
        types = [t for t in types if t != "pisa"]
    day = df.timestamp.dt.normalize().to_numpy()
    bounds = np.flatnonzero(np.r_[True, day[1:] != day[:-1], True])
    starts, ends = bounds[:-1], bounds[1:]
    blocked_until = -1
    for d, (lo, hi) in enumerate(zip(starts, ends)):
        if lo < blocked_until or rng.random() < C.CLEAN_DAY_FRACTION:
            continue
        ctx.day_end = hi
        hi_ev = ctx.n if UNIFORM_ONSETS else hi                    # events may run past midnight (onset still drawn inside the day)
        for _ in range(int(rng.integers(C.EVENTS_PER_EVENT_DAY[0], C.EVENTS_PER_EVENT_DAY[1] + 1))):
            for typ in rng.permutation(types):          # try types until one is feasible
                if typ == "drift":
                    last = ends[min(d + int(C.DRIFT["days"][1]), len(ends)) - 1]
                    ok = inj_drift(ctx, rng, lo, last)
                    if ok:
                        blocked_until = _row_of(ctx, ctx.events[-1]["end"]) + 1
                else:
                    ok = INJECTORS[typ](ctx, rng, lo, hi if typ in COUPLED else hi_ev)
                if ok:
                    break
    if poisson and len(starts):
        n_ev = int(rng.poisson(C.PISA["poisson_rate_per_day"] * len(starts)))
        for d in rng.integers(0, len(starts), size=n_ev):
            for _ in range(5):                                  # retry if the chosen spot is busy
                if inj_pisa(ctx, rng, starts[d], ends[d]):
                    break
    out = df.copy()
    obs = ctx.obs
    if QUANTISE:       # only rows inside an injected event are changed; every normal row stays exactly the clean value
        obs = np.where(ctx.event_id >= 0, quantise_to_sensor(ctx.obs, df.glucose_mgdl.where(~df.is_gap).to_numpy(float)), ctx.obs)
    out["glucose_obs"] = obs
    out["event_id"] = ctx.event_id
    typ = np.array([e["type"] for e in ctx.events] + ["normal"], dtype=object)
    cls = np.array([e["class"] for e in ctx.events] + ["normal"], dtype=object)
    out["label_type"] = typ[ctx.event_id]       # -1 indexes the trailing "normal"
    out["label_class"] = cls[ctx.event_id]
    return out, pd.DataFrame(ctx.events)


def _row_of(ctx: Ctx, t) -> int:
    return int(np.searchsorted(ctx.ts, np.datetime64(t)))
