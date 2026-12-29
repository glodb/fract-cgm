"""Patient-level 5-fold cross-validation on the persons already used by the single-split protocol.
Pool = train (24 per source) + val (8) + test (8) persons. Fold 0 = the existing test persons, so fold 0 reproduces the
single-split run exactly. Folds 1-4 split the other 32 persons per source (8 each). For fold k: test = fold k, validation =
about 25% (max 8) of the remaining persons of each source, train = the rest. Every pool person is tested exactly once, unseen.

downsample(): evaluation-only copies of 5-min series at 15 min (every 3rd reading of the native 5-min grid; no interpolation,
timestamps untouched). Labelled device '...|ds15'. NEVER mixed with native 15-min results and never written to data/clean."""
from __future__ import annotations
import numpy as np, pandas as pd
from . import evalset as ES, protocol as PR

N_FOLDS = 5
CV_SEED = 7
DS_FACTOR = 3
DS_TAG = "|ds15"


def build_table(a: pd.DataFrame) -> pd.DataFrame:
    sp = PR.SPLIT
    te = ES.pick_persons(a, sp, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED).assign(role0="test", fold=0)
    tr = ES.pick_persons(a, sp, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED).assign(role0="train")
    va = ES.pick_persons(a, sp, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED).assign(role0="val")
    rng = np.random.default_rng(CV_SEED); parts = []
    for _, g in pd.concat([tr, va]).groupby("source"):
        g = g.iloc[rng.permutation(len(g))].copy(); g["fold"] = 1 + np.arange(len(g)) % (N_FOLDS - 1); parts.append(g)
    return pd.concat([te] + parts, ignore_index=True)


def split(table: pd.DataFrame, k: int, val_frac: float = 0.25, val_max: int = 8):
    te = table[table.fold == k]
    if k == 0:
        return table[table.role0 == "train"], table[table.role0 == "val"], te
    rest = table[table.fold != k]; rng = np.random.default_rng(PR.VAL_PICK_SEED + k); v, t = [], []
    for _, g in rest.groupby("source"):
        g = g.iloc[rng.permutation(len(g))]
        nv = min(val_max, max(1, int(round(val_frac * len(g))))) if len(g) > 1 else 0
        v.append(g.iloc[:nv]); t.append(g.iloc[nv:])
    return pd.concat(t), pd.concat(v), te


def load(persons: pd.DataFrame, a: pd.DataFrame, max_days: int = PR.MAX_DAYS) -> list[pd.DataFrame]:
    out = []
    for role, g in persons.groupby("role0", sort=False):
        out += ES.load_series(g[["dataset", "source", "patient_id"]], a, PR.SPLIT, role, max_days)
    return out


def downsample(series: list[pd.DataFrame], factor: int = DS_FACTOR) -> list[pd.DataFrame]:
    out = []
    for s in series:
        if int(s.sampling_min.iloc[0]) != 5:
            continue
        d = s.iloc[::factor].reset_index(drop=True).copy()
        d["sampling_min"] = 5 * factor; d["device"] = d.device.astype(str) + DS_TAG
        out.append(d)
    return out


def rate_group(s: pd.DataFrame) -> str:
    """'5', '15' (native) or 'ds15' (downsampled from 5 min)."""
    return "ds15" if str(s.device.iloc[0]).endswith(DS_TAG) else str(int(s.sampling_min.iloc[0]))
