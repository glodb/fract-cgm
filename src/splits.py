"""Train/val/test splits at the level of (patient, day). Three protocols from CLAUDE.md:
  1. same patients, new days   (chronological per person, with a 1-day buffer, no shared day)
  2. unseen patients           (person-level, stratified by source study, several seeds)
  3. unseen dataset            (train/val = MetaboNet persons, test = Shanghai T1DM/T2DM or CGMacros)
'Person' = patient_id: both CGMacros devices of one person are always in the same split.
MetaboNet's own is_test flag is ignored (it splits some subjects across train/test by time); we split ourselves."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FILES = ["metabonet", "shanghai", "cgmacros"]
SEEDS = (0, 1, 2)
MIN_DAYS_SAME_PATIENT = 7        # a person needs >= 7 kept days to take part in split 1
POISON_MIN_DAYS = 21             # "3 or more weeks of data" for the slow-poisoning test


def build_day_table(clean_dir: str = "data/clean") -> pd.DataFrame:
    """One row per (dataset, patient, device, day): readings present and coverage."""
    parts = []
    for name in FILES:
        f = pq.ParquetFile(f"{clean_dir}/{name}.parquet")
        for i in range(f.num_row_groups):
            t = f.read_row_group(i, columns=["dataset", "patient_id", "device", "timestamp", "glucose_mgdl",
                                             "sampling_min"]).to_pandas()
            t["day"] = t.timestamp.dt.normalize()
            t["ok"] = t.glucose_mgdl.notna()
            parts.append(t.groupby(["dataset", "patient_id", "device", "day"], observed=True)
                         .agg(n_readings=("ok", "sum"), sampling_min=("sampling_min", "first")).reset_index())
    d = pd.concat(parts).groupby(["dataset", "patient_id", "device", "day"], observed=True) \
        .agg(n_readings=("n_readings", "sum"), sampling_min=("sampling_min", "first")).reset_index()
    for c in ("dataset", "patient_id", "device"):
        d[c] = d[c].astype(str)
    d["coverage"] = d.n_readings / (1440 // d.sampling_min)
    d["source"] = np.where(d.dataset == "metabonet", d.patient_id.str.split("_", n=1).str[0], d.dataset)
    return d.sort_values(["dataset", "patient_id", "device", "day"]).reset_index(drop=True)


# ---------------------------------------------------------------- 1. same patients, new days
def split_same_patients_new_days(days: pd.DataFrame, train=0.6, val=0.2, buffer_days=1,
                                 min_days=MIN_DAYS_SAME_PATIENT) -> pd.Series:
    """Chronological per person: first 60% of the person's days train, next 20% val, last 20% test.
    `buffer_days` days on each side of a boundary are dropped when the boundary days are adjacent, so no
    window or slow-moving state can straddle two splits.
    Boundaries are computed on the person's union of days, so both CGMacros devices share them."""
    out = pd.Series("", index=days.index, dtype=object)
    for (ds, pid), g in days.groupby(["dataset", "patient_id"], sort=False):
        u = np.sort(g.day.unique())
        if len(u) < min_days:
            continue
        n = len(u); a, b = int(round(n * train)), int(round(n * (train + val)))
        lab = np.array(["train"] * a + ["val"] * (b - a) + ["test"] * (n - b), dtype=object)
        for cut in (a, b):                       # drop the boundary days if they are calendar-adjacent
            if cut > 0 and cut < n and (u[cut] - u[cut - 1]) <= np.timedelta64(buffer_days + 1, "D"):
                lab[max(0, cut - buffer_days):min(n, cut + buffer_days)] = ""
        m = dict(zip(u, lab))
        out[g.index] = g.day.map(m).to_numpy()
    return out


# ---------------------------------------------------------------- 2. unseen patients
def split_unseen_patients(days: pd.DataFrame, seed: int, frac=(0.7, 0.15, 0.15)) -> pd.Series:
    """Person-level split, stratified by source study so every study contributes to train/val/test."""
    rng = np.random.default_rng(seed)
    persons = days[["source", "dataset", "patient_id"]].drop_duplicates().sort_values(["source", "patient_id"])
    role = {}
    for src, g in persons.groupby("source"):
        ids = g.patient_id.to_numpy(); ids = ids[rng.permutation(len(ids))]
        n = len(ids)
        n_test = int(round(n * frac[2])); n_val = int(round(n * frac[1]))
        if n >= 3:
            n_test, n_val = max(n_test, 1), max(n_val, 1)
        else:
            n_test = n_val = 0 if n < 3 else n_val
        for k, pid in enumerate(ids):
            role[(g.dataset.iloc[0], pid)] = "test" if k < n_test else "val" if k < n_test + n_val else "train"
    return pd.Series([role[(a, b)] for a, b in zip(days.dataset, days.patient_id)], index=days.index, dtype=object)


# ---------------------------------------------------------------- 3. unseen dataset
def split_unseen_dataset(days: pd.DataFrame, test_dataset, seed: int = 0, val_frac=0.15) -> pd.Series:
    """Train/val: MetaboNet persons (val = random persons, stratified by source). Test: all of test_dataset
    (str or list). Other datasets are unused ('')."""
    test_dataset = [test_dataset] if isinstance(test_dataset, str) else list(test_dataset)
    assert "metabonet" not in test_dataset
    out = pd.Series("", index=days.index, dtype=object)
    mb = days[days.dataset == "metabonet"]
    s = split_unseen_patients(mb, seed, frac=(1 - val_frac, val_frac, 0.0))
    out[mb.index] = s.replace("test", "val")      # frac test = 0 -> at most the min-1 rule; fold into val
    out[days.dataset.isin(test_dataset)] = "test"
    return out


# ---------------------------------------------------------------- helpers
def poisoning_eligible(days: pd.DataFrame, min_days=POISON_MIN_DAYS) -> pd.DataFrame:
    """Persons with >= 3 weeks (21 kept days) of data, for the slow-poisoning test (section 5b)."""
    g = days.groupby(["dataset", "patient_id"]).agg(kept_days=("day", "nunique"), first=("day", "min"),
                                                    last=("day", "max")).reset_index()
    g["span_days"] = (g["last"] - g["first"]).dt.days + 1
    return g[g.kept_days >= min_days].reset_index(drop=True)


def build_assignments(days: pd.DataFrame, seeds=SEEDS) -> pd.DataFrame:
    a = days.copy()
    a["split1_days"] = split_same_patients_new_days(days)
    for s in seeds:
        a[f"split2_patients_s{s}"] = split_unseen_patients(days, s)
    for name, test in (("shanghai_t1dm", "shanghai_t1dm"), ("shanghai_t2dm", "shanghai_t2dm"), ("cgmacros", "cgmacros")):
        a[f"split3_{name}"] = split_unseen_dataset(days, test)
    return a


def check_no_leakage(a: pd.DataFrame) -> None:
    """Raise AssertionError if any protocol leaks."""
    # 1: a calendar day of a person is in exactly one split; per person train < val < test in time
    g = a[a.split1_days != ""]
    assert (g.groupby(["patient_id", "day"]).split1_days.nunique() == 1).all()
    r = g.groupby(["patient_id", "split1_days"]).day.agg(["min", "max"]).unstack()
    for p, row in r.iterrows():
        if not row.isna().any():
            assert row[("max", "train")] < row[("min", "val")] and row[("max", "val")] < row[("min", "test")], p
    # 2 and 3: a person is in exactly one split
    for c in [c for c in a.columns if c.startswith(("split2", "split3"))]:
        g = a[a[c] != ""]
        assert (g.groupby("patient_id")[c].nunique() == 1).all(), c
    for c in [c for c in a.columns if c.startswith("split3")]:
        te = a[a[c] == "test"]; tr = a[a[c].isin(["train", "val"])]
        assert not set(te.dataset) & set(tr.dataset), c
