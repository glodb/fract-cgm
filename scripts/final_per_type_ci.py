"""Patient-level bootstrap 95% CIs for the per-type recall of the locked test pass, from the STORED per-person counts (results/final_test_counts.csv.gz).
Nothing is rerun or retuned: this only resamples numbers the locked pass already wrote. Point estimates must reproduce results/final_per_type.csv (checked).
Also paired differences cascade minus stage 1 alone per type. 2000 draws, seed 0 (src/protocol.py). Output: results/final_per_type_ci.csv."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR
c = pd.read_csv("results/final_test_counts.csv.gz"); c = c[(c.timeout == 0) & (c.type != "__fa__")]
ref = pd.read_csv("results/final_per_type.csv", dtype={"operating_point": str})
rng = np.random.default_rng(PR.BOOT_SEED); out = []
for rate in (5, 15):
    pids = np.array(sorted(c[c.rate == rate].pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    for tg in ("0.1", "0.2", "0.3", "0.5"):
        def vec(m, t):
            x = c[(c.rate == rate) & (c.model == f"{m}@{tg}") & (c.type == t)].groupby("pid")[["n_det", "n_events"]].sum().reindex(pids).fillna(0)
            return x.n_det.to_numpy(), x.n_events.to_numpy()
        for t in sorted(c[c.rate == rate].type.unique()):
            kc, nc = vec("cascade", t); ks, ns = vec("stage1_alone", t)
            if nc.sum() == 0: continue
            bc = (W @ kc) / np.maximum(W @ nc, 1); bs = (W @ ks) / np.maximum(W @ ns, 1); d = bc - bs
            out.append(dict(sampling_min=rate, operating_point=tg, type=t, n_events=int(nc.sum()), cascade=kc.sum() / nc.sum(), cascade_lo=np.percentile(bc, 2.5), cascade_hi=np.percentile(bc, 97.5),
                            stage1_alone=ks.sum() / ns.sum(), stage1_lo=np.percentile(bs, 2.5), stage1_hi=np.percentile(bs, 97.5), diff=kc.sum() / nc.sum() - ks.sum() / ns.sum(), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5), n_persons=len(pids)))
O = pd.DataFrame(out); O.to_csv("results/final_per_type_ci.csv", index=False)
m = ref[(ref.timeout == 0) & ref.method.isin(["cascade", "stage1_alone"])].pivot_table(index=["sampling_min", "operating_point", "type"], columns="method", values="recall60").reset_index()
j = O.merge(m, on=["sampling_min", "operating_point", "type"], suffixes=("", "_ref")); err = max((j.cascade - j.cascade_ref).abs().max(), (j.stage1_alone - j.stage1_alone_ref).abs().max())
print("rows", len(O), "max abs difference to final_per_type.csv:", round(float(err), 6))
print(O[(O.sampling_min == 5) & (O.operating_point == "0.2")][["type", "n_events", "cascade", "cascade_lo", "cascade_hi", "stage1_alone", "diff", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
