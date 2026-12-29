"""E30 sanity check (validation persons only, DEV1 inj seed 300): is the autoencoder reconstruction error higher on injected windows than on clean ones, and does it react to noise spikes?
Per type: AUROC of score (event rows vs all clean rows of the same rate), median score inside events vs clean, and the share of event rows above the locked 0.2 FA/day threshold. Output results/e30_sanity.csv."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src import evalset as ES, protocol as PR
from src.autoenc import AE
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
ser = ES.load_series(ES.pick_persons_group(a, SP, "val", 8, PR.VAL_PICK_SEED, 1), a, SP, "val", PR.MAX_DAYS); o, e = ES.inject_all(ser, 300)
TH = json.load(open("results/e30/ae_thresholds.json")); rows = []
for k in ("small", "large"):
    m = AE.load(f"results/e30/ae_{k}.pt")
    for rate in (5, 15):
        S, L = [], []
        for s, ev in zip(o, e):
            if int(s.sampling_min.iloc[0]) != rate: continue
            sc = m.score(s); lab = np.full(len(s), "clean", dtype=object); t = s.timestamp.to_numpy()
            for _, r in ev.iterrows(): lab[(t >= np.datetime64(r["start"])) & (t <= np.datetime64(r["end"]))] = r["type"]
            ok = ~s.glucose_obs.isna().to_numpy() & (sc > 0); S.append(sc[ok]); L.append(lab[ok])
        S = np.concatenate(S); L = np.concatenate(L); c = S[L == "clean"]; thr = TH[f"ae_{k}"]["0.2"]
        for ty in sorted(set(L) - {"clean"}):
            x = S[L == ty]
            if len(x) < 20: continue
            rows.append(dict(model=f"ae_{k}", rate=rate, type=ty, n_rows=len(x), median_event=np.median(x), median_clean=np.median(c), p99_clean=np.quantile(c, .99), auroc=roc_auc_score(np.r_[np.zeros(len(c)), np.ones(len(x))], np.r_[c, x]), share_above_thr=float((x >= thr).mean())))
        rows.append(dict(model=f"ae_{k}", rate=rate, type="(clean)", n_rows=len(c), median_event=np.nan, median_clean=np.median(c), p99_clean=np.quantile(c, .99), share_above_thr=float((c >= thr).mean())))
R = pd.DataFrame(rows); R.to_csv("results/e30_sanity.csv", index=False); pd.set_option("display.width", 220); print(R[R.model == "ae_small"].round(3).to_string(index=False)); print("threshold 0.2 FA/day:", TH["ae_small"]["0.2"], TH["ae_large"]["0.2"])
