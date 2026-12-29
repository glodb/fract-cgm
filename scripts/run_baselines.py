"""Step 4a: run CGM-only baselines (Kalman chi-square, CUSUM, Isolation Forest) on injected test series.
Split protocol 2 (unseen patients, seed 0). Fit on train persons only; evaluate on test persons only.
Usage: python scripts/run_baselines.py [per_source=8] [max_days=14]"""
import json, sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, baselines as B, evaluate as E, protocol as PR, bootstrap as Bo

per_source, max_days = PR.TRAIN_PER_SOURCE, PR.MAX_DAYS
SPLIT, INJ_SEEDS = PR.SPLIT, PR.EVAL_SEEDS   # shared protocol (src/protocol.py)
a = pd.read_parquet("data/splits/assignments.parquet")
t0 = time.time()
train = ES.load_series(ES.pick_persons(a, SPLIT, "train", per_source, PR.TRAIN_PICK_SEED), a, SPLIT, "train", max_days)
test = ES.load_series(ES.pick_persons(a, SPLIT, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SPLIT, "test", max_days)
print(f"train series {len(train)}, test series {len(test)}  ({time.time()-t0:.0f}s)", flush=True)

summ, bytype, cfg, per_rows = [], [], {}, []
for step in (5, 15):
    tr = [s for s in train if s.sampling_min.iloc[0] == step]; te = [s for s in test if s.sampling_min.iloc[0] == step]
    if not tr or not te:
        continue
    kf = B.fit_kalman(tr, step); cfg[f"kalman_{step}min"] = kf
    itf = B.IForest(step, fp_rate=0.005).fit(tr); cfg[f"iforest_{step}min"] = dict(fp_rate=0.005, thr=itf.thr)
    print(f"{step} min: {len(tr)} train / {len(te)} test series, kalman {kf}", flush=True)
    for seed in INJ_SEEDS:
        outs, evs = ES.inject_all(te, seed)
        Z, _ = B.innovations(outs, kf)
        det = {"kalman_chi2": [B.kalman_chi2(z, step) for z in Z],
               "cusum": [B.cusum(z) for z in Z],
               "iforest": itf.alarms(outs)}
        for name, al in det.items():
            r = E.summarise(outs, evs, al)
            per_rows.append(r["per_series"].assign(sampling_min=step, inj_seed=seed, detector=name))
            summ.append(dict(sampling_min=step, inj_seed=seed, detector=name, **r["flat"]))
            bt = r["by_type"].reset_index(); bt.insert(0, "detector", name); bt.insert(0, "inj_seed", seed)
            bt.insert(0, "sampling_min", step); bytype.append(bt)
        print("  seed", seed, "done", flush=True)

S = pd.DataFrame(summ); S.to_csv("results/baselines_runs.csv", index=False)
PS = pd.concat(per_rows); PS.to_csv("results/baselines_per_series.csv", index=False)
CI = Bo.boot_ci(PS, ["sampling_min", "detector"], Bo.EVENT_METRICS); CI.to_csv("results/baselines_ci.csv", index=False)
BT = pd.concat(bytype); BT.to_csv("results/baselines_by_type_runs.csv", index=False)
num = [c for c in S.columns if c not in ("sampling_min", "inj_seed", "detector")]
agg = S.groupby(["sampling_min", "detector"])[num].agg(["mean", "std"]); agg.to_csv("results/baselines_summary.csv")
json.dump(dict(per_source=per_source, max_days=max_days, split=SPLIT, inj_seeds=INJ_SEEDS, params=cfg),
          open("results/baselines_config.json", "w"), indent=1, default=float)
pd.set_option("display.width", 220)
print(S.groupby(["sampling_min", "detector"])[["event_recall", "delay_median_min", "false_alarms_per_day", "precision", "f1",
                                                "reading_tpr", "reading_fpr"]].mean().round(3))
print(BT.groupby(["sampling_min", "detector", "type"]).recall.mean().unstack(0).round(2).to_string())
