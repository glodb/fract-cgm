"""NOTICE: not a faithful copy of the method of Baysal et al. (2014). Two settings are PLACEHOLDERS: the maximum length of a compression episode
T_PISA_MAX_MIN = 120 min and the gap length that ends one T_DROPOUT_MAX_MIN = 30 min (their rules d and e name these limits, but the paper gives no
values). The ramp and prior SD used to reset the Kalman state after a dropout are also our own choices (src/baysal_config.py). Results of this
code must not be described as results of their method. Its result files are not part of this release.

Step 4b: Baysal et al. 2014 rule detector on injected test series (same persons/seeds as run_baselines.py).
Variants: the four Table-3 sets exactly as published (rates per minute), and one set RETUNED ON THE TRAINING
SPLIT ONLY (grid = Table-1 values), all reported separately at 5 and 15 min. Test data is never used for tuning.
t_PISA,max / t_dropout,max are PLACEHOLDERS (not given in the paper's text)."""
import itertools, json, sys, time
from multiprocessing import Pool
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, baselines as B, evaluate as E
from src.baysal import baysal_detect
from src import baysal_config as C
from src import protocol as PR, bootstrap as Bo

SPLIT, INJ_SEEDS, TUNE_SEED = PR.SPLIT, PR.EVAL_SEEDS, PR.TUNE_SEED   # shared protocol (src/protocol.py)
a = pd.read_parquet("data/splits/assignments.parquet")
fit = ES.load_series(ES.pick_persons(a, SPLIT, "train", PR.TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, SPLIT, "train", PR.MAX_DAYS)      # Kalman fit (as in baselines)
tune = ES.load_series(ES.pick_persons(a, SPLIT, "train", 2 * PR.TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, SPLIT, "train", PR.MAX_DAYS)    # retune data (train only)
test = ES.load_series(ES.pick_persons(a, SPLIT, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SPLIT, "test", PR.MAX_DAYS)


def tmin(s):
    return ((s.timestamp - s.timestamp.iloc[0]).dt.total_seconds() / 60).to_numpy()


def run_set(outs, evs, p, kf):
    al = [baysal_detect(tmin(s), s.glucose_obs.to_numpy(float), p, kf["q"], kf["r"]) for s in outs]
    return al


_G = {}
def _init(outs, evs, kf):
    _G.update(outs=outs, evs=evs, kf=kf)
def _score(p):
    al = run_set(_G["outs"], _G["evs"], p, _G["kf"])
    r = E.summarise_pisa_target(_G["outs"], _G["evs"], al); r.pop("per_series")
    return p, r


rows, tuned, per_rows = [], {}, []
for step in (5, 15):
    kf = B.fit_kalman([s for s in fit if s.sampling_min.iloc[0] == step], step)
    tr = [s for s in tune if s.sampling_min.iloc[0] == step]; te = [s for s in test if s.sampling_min.iloc[0] == step]
    outs, evs = ES.inject_all(tr, TUNE_SEED)
    grid = [dict(g_in=a_, g_out=b_, g_ratio=c_, band=d_) for a_, b_, c_, d_ in itertools.product(*C.GRID.values())]
    t0 = time.time()
    with Pool(14, initializer=_init, initargs=(outs, evs, kf)) as pool:
        res = pool.map(_score, grid, chunksize=4)
    T = pd.DataFrame([dict(**p, **r) for p, r in res])
    T.to_csv(f"results/baysal_tuning_grid_{step}min.csv", index=False)
    # objective on TRAIN: F1 on PISA events (precision = PISA-overlapping / (those + episodes on clean data))
    best = T.sort_values("f1_pisa", ascending=False).iloc[0]
    tuned[step] = {k: float(best[k]) for k in ("g_in", "g_out", "g_ratio", "band")}
    print(f"{step} min: tuned on {len(tr)} train series ({int(T.n_pisa_events.iloc[0])} PISA events), "
          f"{len(grid)} sets, {time.time()-t0:.0f}s -> {tuned[step]}  train F1={best.f1_pisa:.3f}", flush=True)
    variants = {f"{k} (as published)": v for k, v in C.TABLE3.items()}
    variants["retuned on train"] = tuned[step]
    for seed in INJ_SEEDS:
        outs_t, evs_t = ES.inject_all(te, seed)
        for name, p in variants.items():
            al = run_set(outs_t, evs_t, p, kf)
            r = E.summarise_pisa_target(outs_t, evs_t, al)
            ps = r.pop("per_series").assign(sampling_min=step, inj_seed=seed, variant=name); per_rows.append(ps)
            allr = E.summarise(outs_t, evs_t, al)["flat"]
            rows.append(dict(sampling_min=step, inj_seed=seed, variant=name,
                             published_tpr_pct=p.get("published_tpr"), published_fpr_pct=p.get("published_fpr"),
                             **r, all_events_recall=allr["event_recall"], all_events_fa_per_day=allr["false_alarms_per_day"]))
R = pd.DataFrame(rows); R.to_csv("results/baysal_runs.csv", index=False)
PS = pd.concat(per_rows); PS.to_csv("results/baysal_per_series.csv", index=False)
CI = Bo.boot_ci(PS, ["sampling_min", "variant"], Bo.PISA_METRICS); CI.to_csv("results/baysal_ci.csv", index=False)
num = [c for c in R.columns if c not in ("sampling_min", "inj_seed", "variant")]
R.groupby(["sampling_min", "variant"])[num].agg(["mean", "std"]).to_csv("results/baysal_summary.csv")
cnt = R[R.variant == "trial (as published)"].groupby("sampling_min").agg(seeds=("inj_seed", "nunique"), pisa_events_total=("n_pisa_events", "sum"))
cnt.to_csv("results/baysal_event_counts.csv"); print(cnt)
json.dump(dict(split=SPLIT, inj_seeds=list(INJ_SEEDS), tuned_on="train persons (<=16/source, 14 days), injection seed %d" % TUNE_SEED, tuned=tuned,
               t_pisa_max_min_PLACEHOLDER=C.T_PISA_MAX_MIN, t_dropout_max_min_PLACEHOLDER=C.T_DROPOUT_MAX_MIN),
          open("results/baysal_config.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(R.groupby(["sampling_min", "variant"])[["n_pisa_events", "pisa_recall", "pisa_delay_median_min", "false_alarms_per_day",
      "precision_pisa", "reading_tpr_pct", "reading_fpr_pct", "night_reading_tpr_pct", "night_reading_fpr_pct", "attenuated_reading_tpr_pct", "published_tpr_pct", "published_fpr_pct"]].mean().round(2).to_string())
