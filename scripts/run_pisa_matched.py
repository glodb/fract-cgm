"""NOTICE: not a faithful copy of the method of Baysal et al. (2014). Two settings are PLACEHOLDERS: the maximum length of a compression episode
T_PISA_MAX_MIN = 120 min and the gap length that ends one T_DROPOUT_MAX_MIN = 30 min (their rules d and e name these limits, but the paper gives no
values). The ramp and prior SD used to reset the Kalman state after a dropout are also our own choices (src/baysal_config.py). Results of this
code must not be described as results of their method. Its result files are not part of this release.

Stage 1 vs Baysal 'aggressive (as published)' on compression lows (attenuations), native 15-min series, single split.
Stage-1 alert threshold is set so its pooled false alarms per patient-day equal Baysal aggressive's (724 / 1870 = 0.387);
same pisa_counts() definitions for both; paired patient-level bootstrap (2000) of the recall difference.
The threshold is chosen on the TEST scores (matching an operating point), as in run_matched.py."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = [s for s in ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS) if int(s.sampling_min.iloc[0]) == 15]
allser = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS); idx15 = [i for i, s in enumerate(allser) if int(s.sampling_min.iloc[0]) == 15]
B = pd.read_csv("results/baysal_per_series.csv"); B = B[(B.sampling_min == 15) & B.variant.str.contains("aggressive")]
target = B.false.sum() / B.days.sum(); print(f"Baysal aggressive 15 min: recall {B.det.sum()}/{B.n_pisa.sum()} = {B.det.sum() / B.n_pisa.sum():.3f}, FA/day {target:.3f}")
D = []
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(allser, seed); d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz"); ser, row = d["series"], d["row"]; P = {}
    for v, key in (("stage1", "cutoff_p"), ("stage1_no_forecaster", "abl_no_forecaster_p")):
        arr = [np.full(len(s), np.nan, np.float32) for s in outs]
        for i in range(len(outs)):
            m = ser == i; arr[i][row[m]] = d[key][m]
        P[v] = arr
    D.append((seed, outs, evs, P))
def counts(v, t):
    out = []
    for seed, outs, evs, P in D:
        for i in idx15:
            p = P[v][i]; al = (p >= t) & ~np.isnan(p); c = E.pisa_counts(outs[i], evs[i], al)
            out.append(dict(pid=str(outs[i].patient_id.iloc[0]), inj_seed=seed, n_pisa=c["n_pisa"], det=c["det"], false=c["false"], days=c["days"]))
    return pd.DataFrame(out)
def match(v):
    allp = np.concatenate([P[v][i][~np.isnan(P[v][i])] for _, _, _, P in D for i in idx15]); grid = np.unique(np.quantile(allp, np.linspace(0.80, 0.99995, 40)))
    fa = lambda t: (lambda c: c["false"].sum() / c.days.sum())(counts(v, t)); fas = [fa(t) for t in grid]
    j = next((k for k, f in enumerate(fas) if f <= target), len(grid) - 1); lo, hi = grid[max(j - 1, 0)], grid[j]
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fa(mid) <= target: hi = mid
        else: lo = mid
    return float(hi)
rng = np.random.default_rng(PR.BOOT_SEED); pids = np.array(sorted(B.pid.astype(str).unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
def per_pid(c): return c.groupby("pid")[["n_pisa", "det", "false", "days"]].sum().reindex(pids).fillna(0.0)
bay = per_pid(B.assign(pid=B.pid.astype(str)))
def rec(c, w=None): n, dd = c.n_pisa.to_numpy(), c.det.to_numpy(); return (w @ dd) / np.maximum(w @ n, 1) if w is not None else dd.sum() / n.sum()
rows = []
for v in ("stage1", "stage1_no_forecaster"):
    t = match(v); c = per_pid(counts(v, t)); fa = c["false"].sum() / c.days.sum(); d_bs = rec(c, W) - rec(bay, W); lo, hi = np.percentile(d_bs, [2.5, 97.5])
    r_bs = rec(c, W)
    rows.append(dict(method=v, threshold=t, fa_per_day=fa, recall=rec(c), recall_lo=np.percentile(r_bs, 2.5), recall_hi=np.percentile(r_bs, 97.5), baysal_recall=rec(bay),
                     diff=rec(c) - rec(bay), diff_lo=lo, diff_hi=hi, n_events=int(c.n_pisa.sum()), n_persons=len(pids)))
R = pd.DataFrame(rows); R.to_csv("results/pisa_matched_vs_baysal_15min.csv", index=False); pd.set_option("display.width", 250); print(R.round(3).to_string())
