"""Choose the device-level dropout timeout (minutes without a valid reading before the device alarms) on VALIDATION persons only.
Fixed rule (written before looking at the numbers): per sampling rate, the smallest candidate whose false alarms per patient-day, counted
from the timeout rule alone, are at most 0.10 (so most of the 0.3 to 0.5 false-alarm budget stays for the learned detector); if no candidate
qualifies, the largest. Natural sensor gaps that are not injected dropouts and turn out harmless count as false alarms, because clean data has gaps too.
The detection window of an event is 60 minutes, so candidates stop at 60.  Output: results/device_timeout.json, results/device_timeout_grid.csv."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
CAND = {5: (15, 30, 45, 60), 15: (30, 45, 60)}; BUDGET = 0.10; rows = []
inj = {sd: ES.inject_all(val, sd) for sd in range(200, 205)}
for rate, cands in CAND.items():
    idx = [i for i, s in enumerate(val) if int(s.sampling_min.iloc[0]) == rate]
    for T in cands:
        E.TIMEOUT_MIN.clear(); E.TIMEOUT_MIN[rate] = float(T); E._TO_CACHE.clear()
        fa = days = 0; n_d = d_d = n_all = d_all = 0; nat = 0
        for sd, (outs, evs) in inj.items():
            sub = [outs[i] for i in idx]; sev = [evs[i] for i in idx]
            r = E.summarise(sub, sev, [np.zeros(len(s), bool) for s in sub]); per = r["per_series"]
            fa += int((per.n_eps - per.true_eps).sum()); days += int(per.days.sum())
            ev = pd.concat([e.assign(x=1) for e in sev if len(e)], ignore_index=True); det = []
            for s, e in zip(sub, sev):
                if len(e): det.append(E.evaluate_series(s, e, np.zeros(len(s), bool))["events"])
            det = pd.concat(det); n_d += int((det.type == "dropout").sum()); d_d += int(det[det.type == "dropout"].detected.sum())
        rows.append(dict(rate=rate, timeout_min=T, false_alarms_per_day=fa / days, dropout_recall=d_d / max(n_d, 1), n_dropout=n_d, days=days))
G = pd.DataFrame(rows); print(G.round(3).to_string(index=False)); G.to_csv("results/device_timeout_grid.csv", index=False)
choice = {}
for rate, g in G.groupby("rate"):
    ok = g[g.false_alarms_per_day <= BUDGET]; choice[int(rate)] = float(ok.timeout_min.min() if len(ok) else g.timeout_min.max())
json.dump(dict(timeout_min=choice, rule=f"smallest candidate with timeout-only false alarms <= {BUDGET}/patient-day on validation persons (seeds 200-204); else the largest candidate", budget=BUDGET, candidates={str(k): list(v) for k, v in CAND.items()}), open("results/device_timeout.json", "w"), indent=1)
print("chosen timeout (min):", choice)
