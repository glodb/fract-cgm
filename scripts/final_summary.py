"""Tables of the single test pass (scripts/final_table.py). One row per method x operating point x timeout x sampling rate:
recall within 60 min (headline), recall detected at any time during the event (+30 min grace; secondary), false alarms per patient-day, each with a 95% patient-level bootstrap CI (2000 draws, same person
weights for every row of one sampling rate); per-type recall at every operating point; paired differences cascade minus stage 1 alone. Operating points = thresholds set on DEV1 persons (no timeout).
Outputs <prefix>table.csv, <prefix>per_type.csv, <prefix>diff.csv  (prefix results/final_, or results/dry_ with FINAL_DRY=1)."""
import sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR
P = "results/dry_" if os.environ.get("FINAL_DRY") == "1" else "results/final_"
C = pd.read_csv(P + "test_counts.csv.gz"); rng = np.random.default_rng(PR.BOOT_SEED); rows, trows, drows = [], [], []
ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))
def vec(g, pids):
    ev = g[g.type != "__fa__"]; f = g[g.type == "__fa__"]; ix = lambda s: s.reindex(pids).fillna(0).to_numpy()
    return (ix(ev.groupby("pid").n_events.sum()), ix(ev.groupby("pid").n_det.sum()), ix(ev.groupby("pid").n_det_any.sum()), ix((f.n_eps - f.true_eps).groupby(f.pid).sum()), ix(f.groupby("pid").days.sum()), ev)
for rate in (5, 15):
    cr = C[C.rate == rate]
    if len(cr) == 0: continue
    pids = np.array(sorted(cr.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); store = {}
    for (m, tmo), g in cr.groupby(["model", "timeout"]):
        n, k, ka, e, d, ev = vec(g, pids); method, _, tg = m.partition("@"); b = lambda num, den: (W @ num) / np.maximum(W @ den, 1e-9)
        r = dict(sampling_min=rate, method=method, operating_point=tg, timeout=int(tmo), recall60=k.sum() / max(n.sum(), 1), recall60_lo=ci(b(k, n))[0], recall60_hi=ci(b(k, n))[1],
                 recall_any=ka.sum() / max(n.sum(), 1), recall_any_lo=ci(b(ka, n))[0], recall_any_hi=ci(b(ka, n))[1], fa_per_day=e.sum() / max(d.sum(), 1e-9), fa_lo=ci(b(e, d))[0], fa_hi=ci(b(e, d))[1],
                 n_events=int(n.sum()), n_persons=len(pids)); rows.append(r); store[(m, tmo)] = (b(k, n), b(e, d), k.sum() / max(n.sum(), 1))
        for t, gt in ev.groupby("type"): trows.append(dict(sampling_min=rate, method=method, operating_point=tg, timeout=int(tmo), type=t, n_events=int(gt.n_events.sum()), recall60=gt.n_det.sum() / max(gt.n_events.sum(), 1), recall_any=gt.n_det_any.sum() / max(gt.n_events.sum(), 1)))
    for tmo in (0, 1):
        for tg in ("0.1", "0.2", "0.3", "0.5"):
            for ref in ("stage1_alone", "kalman_chi2", "cusum", "iforest", "autoencoder_small"):
                if (f"cascade@{tg}", tmo) in store and (f"{ref}@{tg}", tmo) in store:
                    a, b_ = store[(f"cascade@{tg}", tmo)], store[(f"{ref}@{tg}", tmo)]; dd = a[0] - b_[0]; ff = a[1] - b_[1]
                    drows.append(dict(sampling_min=rate, timeout=tmo, operating_point=tg, reference=ref, recall60_diff=a[2] - b_[2], lo=ci(dd)[0], hi=ci(dd)[1], fa_diff=float(np.mean(ff)), fa_lo=ci(ff)[0], fa_hi=ci(ff)[1]))
T = pd.DataFrame(rows); T.to_csv(P + "table.csv", index=False); pd.DataFrame(trows).to_csv(P + "per_type.csv", index=False); pd.DataFrame(drows).to_csv(P + "diff.csv", index=False)
pd.set_option("display.width", 260); T["r60"] = [f"{a:.3f} [{b:.3f},{c:.3f}]" for a, b, c in zip(T.recall60, T.recall60_lo, T.recall60_hi)]; T["fa"] = [f"{a:.2f}" for a in T.fa_per_day]; T["any"] = [f"{a:.3f}" for a in T.recall_any]
for rate in (5, 15):
    for tmo in (0, 1):
        if not ((T.sampling_min == rate) & (T.timeout == tmo)).any(): continue
        print(f"\n=== {rate} min, timeout {'ON' if tmo else 'off'}: recall60 [CI] / recall_any / FA per day"); t = T[(T.sampling_min == rate) & (T.timeout == tmo)]
        print(t.pivot_table(index="method", columns="operating_point", values="r60", aggfunc="first").to_string()); print(t.pivot_table(index="method", columns="operating_point", values="fa", aggfunc="first").to_string())
