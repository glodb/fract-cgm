"""E32 insulin / carb features for stage 1 (PAST DATA ONLY, no clock). Source table: data/interim/e32/insulin.parquet (scripts/e32_build_insulin.py, missing rule in results/e32_insulin_rule.md).
Insulin on board (IOB): exponential insulin-action curve (OpenAPS/Loop form, peak 75 min, duration of insulin action DIA chosen on training persons from 3, 4, 5, 6 h).
Everything is scaled by the person's total daily dose (TDD, mean of EARLIER usable days only; population fallback 38 U) so units are comparable between persons. ISF = 1800 / TDD (earlier days only; a rule-of-thumb estimate, not a regression: see log).
Columns: INS_COLS = iob_n, ins30_n, ins60_n, ins120_n, eff, ins_miss120, ins_ok ; CARB_COLS = cob_n, carb60_n, carb_missing. Carbs-on-board: linear decay over 3 h."""
from __future__ import annotations
import numpy as np, pandas as pd

STEP = 5; PEAK = 75.0; TDD_FALLBACK = 38.0
INS_COLS = ["iob_n", "ins30_n", "ins60_n", "ins120_n", "eff", "ins_miss120", "ins_ok"]
CARB_COLS = ["cob_n", "carb60_n", "carb_missing"]
FC_INS = ["iob_n", "ins30_n", "ins60_n", "eff", "ins_ok"]          # inputs added to the forecaster (insulin-only variant)
FC_CARB = ["cob_n", "carb_missing"]
_TABLE = None


def table() -> dict:
    global _TABLE
    if _TABLE is None:
        T = pd.read_parquet("data/interim/e32/insulin.parquet"); _TABLE = {p: g.reset_index(drop=True) for p, g in T.groupby("patient_id")}
    return _TABLE


def action_curve(dia_min: float, peak=PEAK, n=None):
    """Fraction of a dose still active (IOB fraction) at lag j*5 min, j = 0..n-1 (OpenAPS exponential model)."""
    td, tp = float(dia_min), float(peak); tau = tp * (1 - tp / td) / (1 - 2 * tp / td); a = 2 * tau / td; S = 1 / (1 - a + (1 + a) * np.exp(-td / tau))
    t = np.arange(0, int(td // STEP) + 1) * STEP * 1.0
    f = 1 - S * (1 - a) * ((t ** 2 / (tau * td * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1); f = np.clip(f, 0, 1); f[-1] = 0.0; f[0] = 1.0
    return f


def _grid(pid: str):
    g = table()[pid]; t0 = g.timestamp.iloc[0]; n = int((g.timestamp.iloc[-1] - t0) / pd.Timedelta(minutes=STEP)) + 1
    ins = np.zeros(n); miss = np.ones(n, bool); carb = np.zeros(n); k = ((g.timestamp - t0) / pd.Timedelta(minutes=STEP)).round().astype(int).to_numpy()
    ins[k] = g.ins.to_numpy(); miss[k] = g.ins_missing.to_numpy(bool); carb[k] = g.carbs.to_numpy(); return t0, ins, miss, carb, bool(g.has_carb_field.iloc[0])


def tdd_past(t0, ins, miss, n_default=TDD_FALLBACK):
    """per grid row: mean daily total of EARLIER calendar days with >= 70% non-missing insulin rows (fallback population value)."""
    n = len(ins); day = ((t0 + pd.to_timedelta(np.arange(n) * STEP, unit="m")).normalize()); df = pd.DataFrame({"day": day, "ins": ins, "ok": ~miss})
    d = df.groupby("day").agg(tot=("ins", "sum"), ok=("ok", "mean")); d["use"] = d.ok >= 0.7; tot = d.tot.where(d.use)
    prev = tot.shift(1).expanding().mean().fillna(n_default); return day.map(prev).to_numpy(float)


def person_frame(pid: str, dia_min: float) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    t0, ins, miss, carb, has_carb = _grid(pid); n = len(ins); idx = t0 + pd.to_timedelta(np.arange(n) * STEP, unit="m")
    tdd = np.maximum(tdd_past(t0, ins, miss), 5.0); unit = tdd / 10.0; f = action_curve(dia_min)
    iob = np.convolve(ins, f)[:n]; iob_prev = np.r_[0.0, iob[:-1]]; absorbed = np.maximum(iob_prev + ins - iob, 0.0); isf = 1800.0 / tdd
    roll = lambda x, w: pd.Series(x).rolling(w, min_periods=1).sum().to_numpy()
    cob = np.convolve(carb, np.clip(1 - np.arange(36) / 36.0, 0, 1))[:n]
    d = pd.DataFrame({"iob_n": iob / unit, "ins30_n": roll(ins, 6) / unit, "ins60_n": roll(ins, 12) / unit, "ins120_n": roll(ins, 24) / unit, "ins360_n": roll(ins, 72) / unit, "eff": np.clip(-isf * absorbed / 10.0, -10, 0),
                      "ins_miss120": pd.Series(miss.astype(float)).rolling(24, min_periods=1).mean().to_numpy(), "ins_ok": (~miss).astype(float),
                      "cob_n": cob / 50.0, "carb60_n": roll(carb, 12) / 50.0, "carb_missing": float(not has_carb) * np.ones(n)}, index=idx)
    return idx, d.astype(np.float32)


def frames_for(series: list[pd.DataFrame], dia_min: float) -> list[pd.DataFrame]:
    """One feature frame per series (rows aligned to series.timestamp). Rows outside the person's insulin timeline raise (they must not occur)."""
    out, cache = [], {}
    for s in series:
        pid = str(s.patient_id.iloc[0])
        if pid not in cache: cache[pid] = person_frame(pid, dia_min)
        idx, d = cache[pid]; f = d.reindex(pd.DatetimeIndex(s.timestamp))
        if f.isna().any().any(): raise ValueError(f"{pid}: {int(f.isna().any(axis=1).sum())} rows without an insulin record")
        out.append(f.reset_index(drop=True))
    return out
