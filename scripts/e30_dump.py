"""E30 step for int8 export (main venv): weights of the 4 autoencoder nets, representative clean training windows, and DEV1 windows (random subset) with float scores. Validation persons only."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from src import evalset as ES, protocol as PR
from src.autoenc import AE, windows, _clean_windows
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT; rng = np.random.default_rng(0)
def load(role, n, pick, grp): return ES.load_series(ES.pick_persons_group(a, SP, role, n, pick, grp), a, SP, role, PR.MAX_DAYS)
tc = load("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1); o1, e1 = ES.inject_all(load("val", 8, PR.VAL_PICK_SEED, 1), 300)
for k in ("small", "large"):
    m = AE.load(f"results/e30/ae_{k}.pt")
    for st in (5, 15):
        sd = {n: v.numpy() for n, v in m.nets[st].state_dict().items()}; np.savez(f"data/interim/e30/w_{k}_{st}.npz", **sd)
        np.save(f"data/interim/e30/rep_{st}.npy", _clean_windows(tc, st, 20000, np.random.default_rng(0)))
        X = np.concatenate([windows(s.glucose_obs.to_numpy(float), st)[0][windows(s.glucose_obs.to_numpy(float), st)[1]] for s in o1 if int(s.sampling_min.iloc[0]) == st]); X = X[rng.permutation(len(X))[:50000]]
        np.save(f"data/interim/e30/dev1_{st}.npy", X)
print("ok")
