"""Curve analysis for the unseen-type test (E25b). Needs data/interim/loto_scores_seed*.npz from scripts/run_loto.py.
CURVE COMPARISON, NOT A DEPLOYABLE THRESHOLD RULE: every model is scored at the same grid of score thresholds (quantiles of its own test scores),
which gives its recall-versus-false-alarm curve on the test persons. Nothing is chosen from this plot; the validation-threshold table in E25 stays the main result.
Per (model, sampling rate, threshold) and patient we store event counts per type and alarm-episode counts, summed over the 10 injection seeds
-> results/loto_curve_counts.csv (per-patient file, not for publication). scripts/summarise_loto_curve.py makes the tables and figures."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from multiprocessing import Pool
from src import evalset as ES, evaluate as E, protocol as PR

t0 = time.time()
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
TEST = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
STEPS = np.array([int(s.sampling_min.iloc[0]) for s in TEST]); LENS = np.array([len(s) for s in TEST]); OFF = np.r_[0, np.cumsum(LENS)]
SC = {seed: np.load(f"data/interim/loto_scores_seed{seed}.npz") for seed in PR.EVAL_SEEDS}
MODELS = [k for k in SC[1].files]
NG = 32; EXC = np.logspace(np.log10(0.03), np.log10(0.0003), NG)          # exceedance share of valid readings: 3% ... 0.03%
GRID = {}
for m in MODELS:
    for rate in (5, 15):
        sel = np.concatenate([np.arange(OFF[i], OFF[i + 1]) for i in range(len(TEST)) if STEPS[i] == rate])
        v = np.concatenate([SC[sd][m][sel] for sd in PR.EVAL_SEEDS]); v = v[~np.isnan(v)]
        GRID[(m, rate)] = np.quantile(v, 1 - EXC)

def work(seed):
    outs, evs = ES.inject_all(TEST, seed); rows = []
    for m in MODELS:
        p_all = SC[seed][m]
        for i, (s, e) in enumerate(zip(outs, evs)):
            rate = int(STEPS[i]); p = p_all[OFF[i]:OFF[i + 1]]; pid = str(s.patient_id.iloc[0]); ok = ~np.isnan(p)
            for g, thr in enumerate(GRID[(m, rate)]):
                r = E.evaluate_series(s, e, (p >= thr) & ok); ev = r["events"]
                base = dict(model=m, rate=rate, g=g, pid=pid)
                rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
                for typ, gg in (ev.groupby("type") if len(ev) else []):
                    rows.append(dict(base, type=typ, n_events=len(gg), n_det=int(gg.detected.sum()), n_eps=0, true_eps=0, days=0))
    print(f"[{time.time()-t0:5.0f}s] seed {seed} done", flush=True)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    with Pool(4) as pool: parts = pool.map(work, list(PR.EVAL_SEEDS))
    C = pd.concat(parts).groupby(["model", "rate", "g", "pid", "type"], as_index=False)[["n_events", "n_det", "n_eps", "true_eps", "days"]].sum()
    C.to_csv("results/loto_curve_counts.csv", index=False)
    pd.DataFrame([dict(model=m, rate=r, g=g, threshold=t, exceedance=EXC[g]) for (m, r), ths in GRID.items() for g, t in enumerate(ths)]).to_csv("results/loto_curve_grid.csv", index=False)
    print("wrote results/loto_curve_counts.csv", len(C))
