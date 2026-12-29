"""Shared cleaning helpers: native-rate grid, coverage filter, logging."""
from __future__ import annotations
import numpy as np
import pandas as pd

COLUMNS = ["dataset", "patient_id", "device", "timestamp", "glucose_mgdl",
           "sampling_min", "is_gap", "orig_unit"]
MMOL_TO_MGDL = 18.0
MIN_DAY_COVERAGE = 0.70


MAX_FILL_MIN = 360  # holes longer than this are recording breaks: no rows are created


def to_native_grid(ts: pd.Series, vals: pd.Series, sampling_min: int,
                   max_fill_min: int = MAX_FILL_MIN) -> pd.DataFrame:
    """Keep real readings at their own timestamps; insert explicit gap rows (NaN, is_gap=True)
    for missing slots inside holes of at most `max_fill_min` minutes.

    Nothing is resampled or interpolated. Longer holes are treated as recording breaks and get
    no rows. Returns columns timestamp, glucose_mgdl, is_gap.
    """
    df = pd.DataFrame({"timestamp": pd.to_datetime(ts).to_numpy(), "g": vals.to_numpy(dtype=float)})
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    df = df[~df.timestamp.duplicated(keep="first")].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "glucose_mgdl", "is_gap"])
    step = pd.Timedelta(minutes=sampling_min)
    d = np.round(df.timestamp.diff().dt.total_seconds().to_numpy()[1:] / (60 * sampling_min)).astype(int)
    fill = np.where((d > 1) & (d * sampling_min <= max_fill_min))[0]  # hole between row i and i+1
    tv = df.timestamp.to_numpy()
    gap_ts = [tv[i] + step.to_timedelta64() * np.arange(1, d[i]) for i in fill]
    gaps = pd.DataFrame({"timestamp": np.concatenate(gap_ts) if gap_ts else
                         np.array([], dtype="datetime64[ns]"), "g": np.nan})
    out = pd.concat([df, gaps], ignore_index=True).sort_values("timestamp", kind="stable").reset_index(drop=True)
    out = out.rename(columns={"g": "glucose_mgdl"})
    out["is_gap"] = out.glucose_mgdl.isna()
    return out


def coverage_filter(df: pd.DataFrame, log: list[dict]) -> pd.DataFrame:
    """Drop (patient, device, calendar day) groups with <70% of expected readings.

    Expected readings per day = 1440 / sampling_min. Every removal is appended to `log`.
    """
    if df.empty:
        return df
    day = df.timestamp.dt.normalize()
    present = df.glucose_mgdl.notna().groupby([df.dataset, df.patient_id, df.device, day], observed=True, sort=False).transform('sum')
    exp = 1440 // df.sampling_min
    cov = present / exp
    bad = cov < MIN_DAY_COVERAGE
    if bad.any():
        r = (df.loc[bad].assign(day=day[bad], coverage=cov[bad].round(3))
             .groupby(["dataset", "patient_id", "device", "day"], observed=True)
             .agg(coverage=("coverage", "first"), n_slots=("coverage", "size")).reset_index())
        for row in r.itertuples(index=False):
            log.append(dict(dataset=row.dataset, patient_id=row.patient_id, device=row.device,
                            day=str(row.day.date()), reason=f"coverage {row.coverage:.2f} < {MIN_DAY_COVERAGE}"))
    return df.loc[~bad].reset_index(drop=True)
