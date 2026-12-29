"""Natural two-sensor check on CGMacros (Dexcom 5-min + Libre 15-min worn by the same person).
Each Libre reading is paired with the nearest Dexcom reading within PAIR_TOL_MIN. A pair 'disagrees' if
|Dexcom - Libre| > OFFSET_ALLOWANCE_MGDL. The allowance covers the normal between-brand offset; only larger gaps are
treated as evidence that one sensor is faulty. Native samples only (no interpolation)."""
from __future__ import annotations
import numpy as np, pandas as pd

PAIR_TOL_MIN = 2.5
# Maximum Dexcom-to-Libre offset to tolerate. Supplied by the project owner; the source has NOT been verified by me.
OFFSET_ALLOWANCE_MGDL = 58.7
OFFSET_ALLOWANCE_SOURCE = "user_supplied_unverified"


def pair_sensors(df: pd.DataFrame, tol_min: float = PAIR_TOL_MIN) -> pd.DataFrame:
    """df: one CGMacros person, columns timestamp, glucose_mgdl, device, is_gap. Returns paired readings."""
    d = df[~df.is_gap & df.glucose_mgdl.notna()]
    a = d[d.device == "Dexcom"][["timestamp", "glucose_mgdl"]].sort_values("timestamp").rename(columns={"glucose_mgdl": "dexcom"})
    b = d[d.device == "Libre"][["timestamp", "glucose_mgdl"]].sort_values("timestamp").rename(columns={"glucose_mgdl": "libre"})
    if a.empty or b.empty:
        return pd.DataFrame(columns=["timestamp", "dexcom", "libre", "diff"])
    m = pd.merge_asof(b, a.rename(columns={"timestamp": "t_d"}), left_on="timestamp", right_on="t_d",
                      direction="nearest", tolerance=pd.Timedelta(minutes=tol_min)).dropna(subset=["dexcom"])
    m["diff"] = m.dexcom - m.libre
    return m[["timestamp", "dexcom", "libre", "diff"]].reset_index(drop=True)


def disagreement(pairs: pd.DataFrame, allowance: float = OFFSET_ALLOWANCE_MGDL) -> np.ndarray:
    return (pairs["diff"].abs() > allowance).to_numpy()
