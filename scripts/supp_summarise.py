"""Supplement table (POST HOC, thresholds set on TEST scores, NOT locked): recall within 60 min and detected-at-any-time recall at equal realised false alarms (0.1, 0.2, 0.5 per patient-day) along each method's own test-score curve,
mean over the 10 injection seeds, 95% patient-bootstrap CIs (1000 draws, same person weights for all methods), per sampling rate and timeout setting. Targets outside a curve's range are clamped; the share of such draws is reported.
Output results/supp_matched_table.csv, results/supp_matched_diff.csv (cascade minus each other method)."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
T = (0.1, 0.2, 0.5); NB = 1000; C = pd.read_csv("results/supp_matched_counts.csv.gz"); rng = np.random.default_rng(35); rows, drows = [], []
C["method"] = C.model.str.split("@").str[0]
for (rate, tmo), cc in C.groupby(["rate", "timeout"]):
    pids = sorted(cc.pid.unique()); ix = {p: i for i, p in enumerate(pids)}; W = np.vstack([np.ones(len(pids)), rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=NB)]); res = {}
    for m, cm in cc.groupby("method"):
        per_seed = {"rec": [], "any": [], "cl": np.zeros(len(T))}
        for sd, cs in cm.groupby("seed"):
            G = int(cs.g.max()) + 1; ev, de, da, fa, dy = (np.zeros((G, len(pids))) for _ in range(5))
            for g, gg in cs.groupby("g"):
                f = gg[gg.type == "__fa__"]; r = f.pid.map(ix).to_numpy(); fa[g, r] = (f.n_eps - f.true_eps).to_numpy(); dy[g, r] = f.days.to_numpy()
                e = gg[gg.type != "__fa__"].groupby("pid")[["n_events", "n_det", "n_det_any"]].sum(); k = e.index.map(ix).to_numpy(); ev[g, k] = e.n_events.to_numpy(); de[g, k] = e.n_det.to_numpy(); da[g, k] = e.n_det_any.to_numpy()
            f_ = (W @ fa.T) / np.maximum(W @ dy.T, 1e-9); out = {}
            for nm, num in (("rec", de), ("any", da)):
                r_ = (W @ num.T) / np.maximum(W @ ev.T, 1e-9); o = np.zeros((len(W), len(T)))
                for i in range(len(W)): s = np.argsort(f_[i], kind="stable"); o[i] = np.interp(T, f_[i][s], r_[i][s])
                per_seed[nm].append(o)
            per_seed["cl"] += np.mean([[(t < f_[i].min()) or (t > f_[i].max()) for t in T] for i in range(0, len(W), 50)], 0) / cm.seed.nunique()
        res[m] = (np.mean(per_seed["rec"], 0), np.mean(per_seed["any"], 0), per_seed["cl"])
        for j, t in enumerate(T):
            a = res[m][0][:, j]; b = res[m][1][:, j]
            rows.append(dict(sampling_min=rate, timeout=int(tmo), method=m, fa_target=t, recall60=a[0], lo=np.percentile(a[1:], 2.5), hi=np.percentile(a[1:], 97.5), recall_any=b[0], any_lo=np.percentile(b[1:], 2.5), any_hi=np.percentile(b[1:], 97.5), share_clamped=res[m][2][j], n_persons=len(pids)))
    for m in res:
        if m == "cascade": continue
        for j, t in enumerate(T):
            d = res["cascade"][0][:, j] - res[m][0][:, j]; drows.append(dict(sampling_min=rate, timeout=int(tmo), reference=m, fa_target=t, cascade_minus_ref=d[0], lo=np.percentile(d[1:], 2.5), hi=np.percentile(d[1:], 97.5)))
R = pd.DataFrame(rows); R.to_csv("results/supp_matched_table.csv", index=False); pd.DataFrame(drows).to_csv("results/supp_matched_diff.csv", index=False); pd.set_option("display.width", 250)
R["txt"] = [f"{a:.3f} [{b:.3f},{c:.3f}]" for a, b, c in zip(R.recall60, R.lo, R.hi)]
for (rate, tmo), g in R.groupby(["sampling_min", "timeout"]): print(f"\n== {rate} min, timeout {'ON' if tmo else 'off'}: recall60 at equal false alarms (thresholds set post hoc on test scores, not locked)"); print(g.pivot(index="method", columns="fa_target", values="txt").to_string())
