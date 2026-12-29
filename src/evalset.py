"""Build injected evaluation series from the clean parquet + split assignments."""
from __future__ import annotations
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from . import inject as I

COLS = ["dataset", "patient_id", "device", "timestamp", "glucose_mgdl", "sampling_min", "is_gap", "orig_unit"]
FILE_OF = {"metabonet": "metabonet", "shanghai_t1dm": "shanghai", "shanghai_t2dm": "shanghai", "cgmacros": "cgmacros"}


def pick_persons(assign: pd.DataFrame, col: str, role: str, per_source: int, seed: int) -> pd.DataFrame:
    """Up to `per_source` persons of each source study that have `role` in split column `col`."""
    rng = np.random.default_rng(seed)
    p = assign[assign[col] == role][["dataset", "source", "patient_id"]].drop_duplicates()
    out = []
    for _, g in p.groupby("source"):
        g = g.iloc[rng.permutation(len(g))[:per_source]]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def pick_persons_group(assign: pd.DataFrame, col: str, role: str, per_source: int, seed: int, group: int) -> pd.DataFrame:
    """FRESH, DISJOINT person groups from the same permutation as pick_persons: group 0 = exactly pick_persons(...) (the original validation persons),
    group k = persons [k*per_source, (k+1)*per_source) of each source's permutation. Sources with fewer persons give smaller (or empty) later groups.
    Rule (2026-12-21): every round of design choices uses a NEW group; a group that has been used to choose something is never used to choose again."""
    rng = np.random.default_rng(seed)
    p = assign[assign[col] == role][["dataset", "source", "patient_id"]].drop_duplicates()
    out = []
    for _, g in p.groupby("source"):
        g = g.iloc[rng.permutation(len(g))[group * per_source:(group + 1) * per_source]]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def load_series(persons: pd.DataFrame, assign: pd.DataFrame, col: str, role: str, max_days: int,
                clean_dir: str = "data/clean") -> list[pd.DataFrame]:
    """One DataFrame per (patient, device): the first `max_days` calendar days assigned `role`."""
    series = []
    for ds, pp in persons.groupby("dataset"):
        t = pq.read_table(f"{clean_dir}/{I_FILE(ds)}.parquet", columns=COLS,
                          filters=[("patient_id", "in", list(pp.patient_id))]).to_pandas()
        t = t[t.dataset == ds]
        t["day"] = t.timestamp.dt.normalize()
        ok = assign[(assign[col] == role) & (assign.dataset == ds)][["patient_id", "device", "day"]]
        t = t.merge(ok, on=["patient_id", "device", "day"])
        for c in ("dataset", "patient_id", "device"):
            t[c] = t[c].astype(str)
        for _, g in t.groupby(["patient_id", "device"]):
            days = np.sort(g.day.unique())[:max_days]
            g = g[g.day.isin(days)].sort_values("timestamp").drop(columns="day").reset_index(drop=True)
            if len(g) > 0:
                series.append(g)
    return series


def I_FILE(ds):
    return FILE_OF[ds]


def inject_all(series: list[pd.DataFrame], seed: int):
    outs, evs = [], []
    for s in series:
        o, e = I.inject_series(s, seed=seed)
        outs.append(o); evs.append(e)
    return outs, evs
