"""Timestamp-leakage check (before any time-of-day feature is used for filtering): is the time of day of injected event ONSETS spread like the time of day of
normal windows? Uses train persons (seeds 100/101), validation persons (seed 200); test persons are not loaded.
Compares, per event type and overall, the onset hour histogram (24 bins) with the hour histogram of all valid readings that lie outside any event window,
with a chi-square test and the total-variation distance. Output results/timestamp_leak_check.csv + results/timestamp_leak_check.txt."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import chisquare
from src import evalset as ES, protocol as PR
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick): return ES.load_series(ES.pick_persons(a, SP, role, n, pick), a, SP, role, PR.MAX_DAYS)
sets = [("train", load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), PR.NN_TRAIN_INJ_SEEDS), ("val", load("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), (PR.NN_VAL_INJ_SEED,))]
rows = []; ons = []; base = np.zeros(24)
for name, ser, seeds in sets:
    for sd in seeds:
        outs, evs = ES.inject_all(ser, sd)
        for s, e in zip(outs, evs):
            h = s.timestamp.dt.hour.to_numpy(); ok = (s.event_id.to_numpy() < 0) & ~np.isnan(s.glucose_obs.to_numpy(float))
            base += np.bincount(h[ok], minlength=24)
            for r in e.itertuples(): ons.append((name, r.type, pd.Timestamp(r.start).hour + pd.Timestamp(r.start).minute / 60, int(s.sampling_min.iloc[0])))
O = pd.DataFrame(ons, columns=["split", "type", "hour", "step"]); pb = base / base.sum()
def row(lab, sub):
    c = np.bincount(sub.hour.astype(int).clip(0, 23), minlength=24); n = c.sum()
    if n < 20: return None
    return dict(group=lab, n_onsets=int(n), chi2_p=float(chisquare(c, pb * n).pvalue), tv_distance=float(0.5 * np.abs(c / n - pb).sum()), night_share_00_08=float(c[:8].sum() / n), night_share_normal=float(pb[:8].sum()))
for lab, sub in [("ALL events", O)] + [(t, g) for t, g in O.groupby("type")] + [("ALL, 5 min", O[O.step == 5]), ("ALL, 15 min", O[O.step == 15])]:
    r = row(lab, sub)
    if r: rows.append(r)
R = pd.DataFrame(rows); R.to_csv("results/timestamp_leak_check.csv", index=False)
txt = R.round(4).to_string(index=False) + "\n\nnormal-window hour share (00..23): " + " ".join(f"{x:.3f}" for x in pb) + "\nall-onset hour share (00..23):    " + " ".join(f"{x:.3f}" for x in np.bincount(O.hour.astype(int).clip(0, 23), minlength=24) / len(O)) + "\n"
open("results/timestamp_leak_check.txt", "w").write(txt); print(txt)
