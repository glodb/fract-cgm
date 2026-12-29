"""Pre-rerun audit: looks for bugs, leaks and metric loopholes that could make results look better than they are.
 A  identity and splits: patient-id collisions, train/val/test overlap (single split and every CV fold), identical data in two different persons
 B  injection integrity: rows outside an event equal the clean data, every event really changes the data, resolution of injected values
 C  causality / no peeking: features of row t must not change when later rows, the clean column, the gap flag or the labels are changed
 D  nuisance leak scan: how well can 'uninformative' properties (decimals, ties, digit, timestamp grid, position in series, day index) separate each type from normal
 E  metric loopholes: oracle, always-on, random and early-alarm detectors through the real evaluation code
Usage: python scripts/audit_pipeline.py > results/audit_report.txt"""
import sys, hashlib
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src import evalset as ES, protocol as PR, cvsets as CV, evaluate as E, baselines as B, stage1_features as F, forecaster as Fc, stage2 as S2

pd.set_option("display.width", 220)
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def head(t): print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)
FLAGS = []
def flag(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok: FLAGS.append(msg)

# ------------------------------------------------------------------------------------------------ A
head("A. identity and splits")
pp = a[["dataset", "source", "patient_id"]].drop_duplicates()
dup = pp.groupby("patient_id").size(); print("patients:", len(pp), " patient_id strings used by more than one (dataset, source):", int((dup > 1).sum()))
dup_ds = pp.groupby("patient_id").dataset.nunique(); print("  ids shared across different datasets:", int((dup_ds > 1).sum()), " examples:", list(dup[dup > 1].index[:5]))
for col in [c for c in a.columns if c.startswith("split") and c != "split1_days"]:      # split 1 is by days: the same person is in every role by design
    roles = a[a[col].isin(["train", "val", "test"])].groupby(["dataset", "patient_id"])[col].nunique()
    flag(int((roles > 1).sum()) == 0, f"{col}: no person appears in more than one role (violations: {int((roles > 1).sum())})")
tab = CV.build_table(a); key = lambda d: set(zip(d.dataset, d.patient_id))
folds = [tab[tab.fold == k] for k in range(CV.N_FOLDS)]
flag(all(not (key(folds[i]) & key(folds[j])) for i in range(5) for j in range(i + 1, 5)), "CV test folds are pairwise disjoint by (dataset, patient_id)")
for k in range(CV.N_FOLDS):
    ptr, pva, pte = CV.split(tab, k)
    flag(not (key(ptr) & key(pte)) and not (key(pva) & key(pte)) and not (key(ptr) & key(pva)), f"fold {k}: train/val/test disjoint (n={len(ptr)}/{len(pva)}/{len(pte)})")
cvp = pd.concat(folds); print("persons by (dataset,patient_id):", len(key(cvp)), " distinct patient_id strings:", cvp.patient_id.nunique(), "(bootstrap groups by the string)")
flag(len(key(cvp)) == cvp.patient_id.nunique(), "no two CV test persons share a patient_id string (patient bootstrap does not merge persons)")
# identical data in different persons: hash 24 consecutive readings (clean) at every 40th position
allp = pd.concat([tab[["dataset", "source", "patient_id"]]]).drop_duplicates()
H = {}
for ds, g in allp.groupby("dataset"):
    import pyarrow.parquet as pq
    t = pq.read_table(f"data/clean/{ES.I_FILE(ds)}.parquet", columns=["dataset", "patient_id", "device", "timestamp", "glucose_mgdl"], filters=[("patient_id", "in", list(g.patient_id))]).to_pandas()
    t = t[t.dataset == ds]
    for (pid, dev), x in t.groupby(["patient_id", "device"]):
        v = np.round(x.sort_values("timestamp").glucose_mgdl.to_numpy(float), 2)
        for i in range(0, len(v) - 24, 40):
            w = v[i:i + 24]
            if np.isnan(w).any() or np.std(w) < 3: continue
            H.setdefault(hashlib.md5(w.tobytes()).hexdigest(), set()).add((ds, pid))
# second pass, independent of where a series starts: hash the readings of each calendar day between 06:00 and 08:00 (timestamp aligned, values only)
for ds, g in allp.groupby("dataset"):
    t = pq.read_table(f"data/clean/{ES.I_FILE(ds)}.parquet", columns=["dataset", "patient_id", "device", "timestamp", "glucose_mgdl"], filters=[("patient_id", "in", list(g.patient_id))]).to_pandas()
    t = t[(t.dataset == ds) & (t.timestamp.dt.hour >= 6) & (t.timestamp.dt.hour < 8)]
    for (pid, dev, day), x in t.groupby(["patient_id", "device", t.timestamp.dt.normalize()]):
        v = np.round(x.sort_values("timestamp").glucose_mgdl.to_numpy(float), 2)
        if len(v) < 6 or np.isnan(v).any() or np.std(v) < 3: continue
        H.setdefault("d" + hashlib.md5(v.tobytes()).hexdigest(), set()).add((ds, pid))
coll = [s for s in H.values() if len({p for _, p in s}) > 1]
print("windows of 24 readings found in more than one person:", len(coll), " examples:", [sorted(c) for c in coll[:3]])
cross = [c for c in coll if len(c) > 1]
flag(len(coll) == 0, f"no identical 24-reading sequence appears in two different persons (collisions: {len(coll)})")
# the two CGMacros devices of one person: same person must never be in two different roles (checked above via patient_id); check devices
# ------------------------------------------------------------------------------------------------ B
head("B. injection integrity (validation persons, seed 200)")
val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
outs, evs = ES.inject_all(val, 200); S = pd.concat(outs, ignore_index=True)
clean = S.glucose_mgdl.where(~S.is_gap); obs = S.glucose_obs; ev_row = S.event_id >= 0
diff_out = (np.abs(obs - clean) > 1e-9) & ~(obs.isna() & clean.isna())
flag(int((diff_out & ~ev_row).sum()) == 0, f"rows outside labelled events equal the clean data (changed rows outside events: {int((diff_out & ~ev_row).sum())})")
E_all = pd.concat([e.assign(pid=s.patient_id.iloc[0]) for s, e in zip(outs, evs) if len(e)], ignore_index=True)
chg = []
for s, e in zip(outs, evs):
    for r in e.itertuples():
        m = (s.event_id == r.event_id).to_numpy(); c = s.glucose_mgdl.where(~s.is_gap).to_numpy(float)[m]; o = s.glucose_obs.to_numpy(float)[m]
        chg.append(dict(type=r.type, rows=int(m.sum()), frac_changed=float((~np.isclose(c, o, atol=1e-6, equal_nan=True)).mean()) if m.any() else np.nan,
                        max_abs=float(np.nanmax(np.abs(o - c))) if m.any() and not np.isnan(o - c).all() else 0.0))
C = pd.DataFrame(chg); print("events:", len(C), "(types x count)"); print(C.groupby("type").agg(n=("rows", "size"), rows_med=("rows", "median"), frac_changed_median=("frac_changed", "median"),
                                                                                   share_events_unchanged=("frac_changed", lambda x: float((x < 0.05).mean())), max_abs_median=("max_abs", "median")).round(3).to_string())
print("  (share_events_unchanged = events where fewer than 5% of their rows differ from the clean data: they cannot be detected by any method)")
print("injected readings with decimals vs normal, by type (after the rounding fix):")
res = np.where(S.dataset.str.startswith("shanghai"), 1.8, 1.0); frac = (np.abs(obs / res - np.round(obs / res)) > 1e-4)
t = S.label_type.where(S.event_id >= 0, "normal"); print(pd.DataFrame(dict(t=t, f=frac)).dropna().groupby("t").f.mean().round(3).to_string())
# ------------------------------------------------------------------------------------------------ C
head("C. causality and no peeking (stage-1 features, forecaster residual, stage-2 windows)")
train = ES.load_series(ES.pick_persons(a, SP, "train", 3, PR.TRAIN_PICK_SEED), a, SP, "train", 6)
kf = {st: B.fit_kalman([s for s in train if int(s.sampling_min.iloc[0]) == st], st) for st in (5, 15) if any(int(s.sampling_min.iloc[0]) == st for s in train)}
lim = F.fit_rate_limits(train); gcol = lambda s_: s_.glucose_mgdl.where(~s_.is_gap).to_numpy(float)
nets = Fc.fit_forecasters(train, val[:6], gcol, kind="linear")
sel = [s for s in outs if int(s.sampling_min.iloc[0]) in kf][:8]
def feats(series): return [pd.concat([f, c], axis=1) for f, c in zip(F.build_features(series, kf, lim), Fc.features(series, nets))]
base = feats(sel); rng = np.random.default_rng(0); bad = []
for j, s in enumerate(sel):
    n = len(s); t0 = int(n * 0.6); s2 = s.copy(); g = s2.glucose_obs.to_numpy(float).copy(); g[t0 + 1:] = np.where(np.isnan(g[t0 + 1:]), np.nan, g[t0 + 1:] + rng.normal(0, 60, n - t0 - 1)); s2["glucose_obs"] = g
    f2 = feats([s2 if k == j else x for k, x in enumerate(sel)])[j]; d = np.nanmax(np.abs(base[j].iloc[:t0 + 1].to_numpy(float) - f2.iloc[:t0 + 1].to_numpy(float)), axis=0)
    bad += [(c, float(v)) for c, v in zip(base[j].columns, d) if v > 1e-4]
flag(not bad, f"features at rows <= t do not change when readings after t change (columns that changed: {sorted({c for c, _ in bad})})")
s3 = [x.assign(glucose_mgdl=-1.0, is_gap=True).drop(columns=["event_id", "label_type", "label_class"]) for x in sel]; f3 = feats(s3)
dmax = max(float(np.nanmax(np.abs(b.to_numpy(float) - f.to_numpy(float)))) for b, f in zip(base, f3))
flag(dmax < 1e-6, f"features do not read the clean column, the gap flag or the labels (max change when they are destroyed: {dmax:.2e})")
# stage-2 windows
Wb = [S2.series_windows(s, int(s.sampling_min.iloc[0]))[0] for s in sel]; s4 = [x.assign(glucose_mgdl=-1.0, is_gap=True) for x in sel]
flag(all(np.allclose(w, S2.series_windows(x, int(x.sampling_min.iloc[0]))[0], equal_nan=True) for w, x in zip(Wb, s4)), "stage-2 windows depend only on glucose_obs")
print("note: stage_1 feature 'g' uses ffill().bfill(): the first rows before the first valid reading are back-filled (affects only the start of a series)")
# ------------------------------------------------------------------------------------------------ D
head("D. nuisance-property leak scan: AUROC of single 'uninformative' properties, injected type vs normal rows (0.5 = no information)")
tsd = S.groupby(["patient_id", "device"]).timestamp.diff().dt.total_seconds().div(60)
idx_frac = S.groupby(["patient_id", "device"]).cumcount() / S.groupby(["patient_id", "device"]).timestamp.transform("size")
day_idx = S.groupby(["patient_id", "device"]).timestamp.transform(lambda x: (x.dt.normalize() - x.dt.normalize().min()).dt.days)
vals = obs.to_numpy(float); props = {"has_decimals": frac.astype(float), "value_mod_5": np.nan_to_num(np.abs(vals) % 5, nan=-1), "last_digit": np.nan_to_num(np.round(vals) % 10, nan=-1),
                                     "minute_of_hour": S.timestamp.dt.minute.astype(float), "seconds": S.timestamp.dt.second.astype(float), "dt_prev_min": tsd.fillna(0),
                                     "position_in_series": idx_frac, "day_index": day_idx.astype(float), "is_nan": obs.isna().astype(float), "same_as_prev": (obs.diff() == 0).astype(float)}
rows = []
tt = S.label_type.where(S.event_id >= 0, "normal")
for typ in sorted(set(tt) - {"normal"}):
    m = (tt == typ) | (tt == "normal"); y = (tt[m] == typ).astype(int)
    r = {"type": typ, "n": int((tt == typ).sum())}
    for p, v in props.items():
        x = pd.Series(v)[m]; r[p] = float(roc_auc_score(y, x.fillna(-1))) if y.nunique() > 1 and x.nunique() > 1 else np.nan
    rows.append(r)
R = pd.DataFrame(rows).set_index("type"); print(R.round(3).to_string())
print("  expected to differ from 0.5 legitimately: is_nan and same_as_prev for dropout / frozen / replay; day_index/position for drift (it starts late in the series). Anything else far from 0.5 is a candidate leak.")
legit = {("dropout", "is_nan"), ("dropout", "dt_prev_min"), ("frozen", "same_as_prev"), ("frozen", "value_mod_5"), ("drift", "day_index"), ("drift", "position_in_series")}
susp = [(t, p, round(R.loc[t, p], 3)) for t in R.index for p in R.columns if p not in ("n",) and abs(R.loc[t, p] - 0.5) > 0.12 and (t, p) not in legit and R.loc[t, p] == R.loc[t, p]]
print("candidates (|AUROC-0.5| > 0.12, not on the expected list):", susp)
# ------------------------------------------------------------------------------------------------ E
head("E. metric loopholes: trivial detectors through the real evaluation code (validation persons, seed 200)")
def run(alarm_fn):
    al = [alarm_fn(s, e) for s, e in zip(outs, evs)]; r = E.summarise(outs, evs, al)["flat"]; return r
valid = lambda s: ~np.isnan(s.glucose_obs.to_numpy(float))
def oracle(s, e):
    m = np.zeros(len(s), bool)
    for ev in e.itertuples(): a0, a1 = E.attribution_window(ev); m |= (s.timestamp.to_numpy() >= a0) & (s.timestamp.to_numpy() <= a1)
    return m & valid(s)
def random_rate(rate_per_day):
    rg = np.random.default_rng(1)
    def f(s, e):
        step = int(s.sampling_min.iloc[0]); p = rate_per_day * step / 1440; return (rg.random(len(s)) < p) & valid(s)
    return f
TESTS = {"oracle (alarm only inside event windows)": oracle, "always on": lambda s, e: valid(s), "alarm every other hour": lambda s, e: (np.arange(len(s)) % max(1, 120 // int(s.sampling_min.iloc[0])) == 0) & valid(s),
         "random, 0.5 episodes/day": random_rate(0.5), "random, 5 per day": random_rate(5), "random, 50 per day": random_rate(50), "never": lambda s, e: np.zeros(len(s), bool)}
out = []
for name, fn in TESTS.items():
    r = run(fn); alarm_share = float(np.mean(np.concatenate([fn(s, e) for s, e in zip(outs, evs)])))
    out.append(dict(detector=name, event_recall=r["event_recall"], false_alarms_per_day=r["false_alarms_per_day"], precision=r["precision"], share_of_readings_in_alarm=alarm_share))
O = pd.DataFrame(out); print(O.round(3).to_string(index=False))
lo = O.set_index("detector")
flag(lo.loc["always on", "false_alarms_per_day"] > 3, f"an always-on alarm is NOT rewarded: it shows {lo.loc['always on','false_alarms_per_day']:.2f} false alarms/day, recall {lo.loc['always on','event_recall']:.2f} (a metric that counts only episodes lets one endless alarm look perfect)")
ev_o = E.summarise(outs, evs, [oracle(s, e) for s, e in zip(outs, evs)])["by_type"]
print("oracle recall by type:", ev_o.recall.round(2).to_dict())
flag(float(ev_o.drop(index="dropout", errors="ignore").recall.min()) > 0.97, "oracle reaches recall ~1 for every type except dropout (a gap has no readings to alarm on: ceiling shown above)")
print("\nFLAGS:", FLAGS if FLAGS else "none")
