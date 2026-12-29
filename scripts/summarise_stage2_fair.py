"""Summaries for the fair stage-2 run (needs scripts/stage2_fair.py final). Mean over the 5 training seeds; 95% CI = patient-level bootstrap of the seed-mean
(same person weights for every seed); 'sd_seeds' = standard deviation of the point estimate across the 5 training seeds.
Metrics as in summarise_stage2.py: recall_anom, type_acc, class_acc (anomalous windows without drift), false_pos (normal windows), capture,
auroc (anomaly score 1 - P(normal); anomalous without drift vs normal; and auroc_incl_drift). Reference model 'stage1' = the stage-1 score on the same windows.
Output results/stage2_fair_summary.csv."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR, stage2 as S2

C = pd.read_csv("results/stage2_fair_counts.csv.gz"); H = pd.read_csv("results/stage2_fair_hist.csv.gz")
C["tn"] = C.t.map(lambda i: S2.TYPES[i]); rng = np.random.default_rng(PR.BOOT_SEED); rows = []
GROUPS = {"anomalous_ex_drift": [t for t in S2.TYPES[1:] if t != "drift"], "bias+delay+stealthy": ["bias", "delay", "stealthy_meal"], "faults_ex_drift": [t for t in S2.FAULTS if t != "drift"],
          "attacks": [t for t in S2.TYPES[1:] if t not in S2.FAULTS]}
ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))
for (model, rate), g in C.groupby(["model", "rate"]):
    pids = np.array(sorted(g.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); mseeds = sorted(g.mseed.unique())
    for sub, gs in g.groupby("subset"):
        def arr(df, k, ms):
            return df[df.mseed == ms].groupby(["pid", "tn"])[k].sum().unstack("tn").reindex(pids).fillna(0.0)
        ga = g[g.subset == "all"]
        def add(metric, name, numk, ts, denk="n", den_all=False):
            est, boots = [], []
            for ms in mseeds:
                src_den = arr(ga if den_all else gs, denk, ms); nu = arr(gs, numk, ms)
                cols = [t for t in ts if t in nu.columns]; dc = [t for t in ts if t in src_den.columns]
                if not dc: return
                n_ = nu[cols].sum(1).to_numpy() if cols else np.zeros(len(pids)); d_ = src_den[dc].sum(1).to_numpy()
                if d_.sum() == 0: return
                est.append(n_.sum() / d_.sum()); boots.append((W @ n_) / np.maximum(W @ d_, 1))
            b = np.mean(boots, 0); lo, hi = ci(b); rows.append(dict(model=model, rate=rate, subset=sub, metric=metric, group=name, estimate=float(np.mean(est)), ci_low=lo, ci_high=hi, sd_seeds=float(np.std(est)), n_seeds=len(mseeds), n_persons=len(pids)))
        for name, ts in list(GROUPS.items()) + [(t, [t]) for t in S2.TYPES[1:]]:
            add("recall_anom", name, "n_pred_anom", ts); add("type_acc", name, "n_type_ok", ts); add("class_acc", name, "n_class_ok", ts)
            if sub != "all": add("capture", name, "n", ts, "n", True)
        add("false_pos", "normal", "n_pred_anom", ["normal"])
for (model, rate), h in H.groupby(["model", "rate"]):
    pids = np.array(sorted(h.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); ix = {p: i for i, p in enumerate(pids)}
    def auc(p, n): cn = np.cumsum(n) - n; return (p * (cn + 0.5 * n)).sum() / max(p.sum() * n.sum(), 1)
    for name, poscats in (("anomalous_vs_normal", (1,)), ("anomalous_incl_drift_vs_normal", (1, 2)), ("drift_vs_normal", (2,))):
        est, boots = [], []
        for ms in sorted(h.mseed.unique()):
            hm = h[h.mseed == ms]; P = np.zeros((len(pids), 200)); N = np.zeros((len(pids), 200))
            for r in hm.itertuples():
                if r.cat == 0: N[ix[r.pid], min(r.b, 199)] += r.n
                elif r.cat in poscats: P[ix[r.pid], min(r.b, 199)] += r.n
            est.append(auc(P.sum(0), N.sum(0))); boots.append([auc(w @ P, w @ N) for w in W[:500]])
        lo, hi = ci(np.mean(boots, 0)); rows.append(dict(model=model, rate=rate, subset="all", metric="auroc", group=name, estimate=float(np.mean(est)), ci_low=lo, ci_high=hi, sd_seeds=float(np.std(est)), n_seeds=len(est), n_persons=len(pids)))
Sm = pd.DataFrame(rows); Sm.to_csv("results/stage2_fair_summary.csv", index=False)
pd.set_option("display.width", 250); Sm["v"] = [f"{r.estimate:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}] sd {r.sd_seeds:.3f}" for r in Sm.itertuples()]
for rate in (5, 15):
    for m in ("type_acc", "recall_anom", "class_acc"):
        t = Sm[(Sm.rate == rate) & (Sm.metric == m) & (Sm.group == "anomalous_ex_drift")]
        print(f"\nrate {rate}, {m}, anomalous windows excluding drift"); print(t.pivot_table(index="subset", columns="model", values="v", aggfunc="first").to_string())
    print("\nauroc / false positives, all windows"); print(Sm[(Sm.rate == rate) & (Sm.subset == "all") & Sm.metric.isin(["false_pos", "auroc"])].pivot_table(index=["metric", "group"], columns="model", values="v", aggfunc="first").to_string())
