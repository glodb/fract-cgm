"""Summaries with patient-level bootstrap CIs for stage 2 (needs scripts/run_stage2.py).
Window-level metrics per model, rate and subset (all windows / escalated by stage-1 uncertainty or score at 10, 20, 30%):
  recall_anom   : share of anomalous windows predicted not-normal (excluding drift: a days-long offset that starts at ~0)
  type_acc      : share of anomalous windows with the exact type right
  class_acc     : share of anomalous windows with fault-vs-attack right
  false_pos     : share of normal windows predicted not-normal
  capture       : share of ALL anomalous test windows (excl. drift) that fall inside the escalated subset (does not depend on stage 2)
  auroc         : anomaly score 1 - P(normal), all windows (pooled over persons; binned in 200 bins)
Per type: recall_<type> and type_acc_<type>. Output results/stage2_summary.csv."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR, stage2 as S2

C = pd.read_csv("results/stage2_counts.csv.gz"); H = pd.read_csv("results/stage2_score_hist.csv.gz")
C["tn"] = C.t.map(lambda i: S2.TYPES[i]); rng = np.random.default_rng(PR.BOOT_SEED)
rows = []
GROUPS = {"anomalous_ex_drift": [t for t in S2.TYPES[1:] if t != "drift"], "bias+delay+stealthy": ["bias", "delay", "stealthy_meal"], "faults_ex_drift": [t for t in S2.FAULTS if t != "drift"],
          "attacks": [t for t in S2.TYPES[1:] if t not in S2.FAULTS]}
for (model, rate), g in C.groupby(["model", "rate"]):
    pids = np.array(sorted(g.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    for sub, gs in g.groupby("subset"):
        piv = {k: gs.groupby(["pid", "tn"])[k].sum().unstack("tn").reindex(pids).fillna(0.0) for k in ("n", "n_pred_anom", "n_type_ok", "n_class_ok")}
        ga = C[(C.model == model) & (C.rate == rate) & (C.subset == "all")]; n_all = ga.groupby(["pid", "tn"]).n.sum().unstack("tn").reindex(pids).fillna(0.0)
        def ratio(num, den):
            nu, de = num.sum(1).to_numpy(), den.sum(1).to_numpy(); return nu.sum() / max(de.sum(), 1), (W @ nu) / np.maximum(W @ de, 1)
        def add(metric, typ, num, den):
            pt, bs = ratio(num, den)
            if den.sum().sum() > 0: rows.append(dict(model=model, rate=rate, subset=sub, metric=metric, group=typ, estimate=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), n=int(den.sum().sum()), n_persons=len(pids)))
        cols = lambda df, ts: df[[t for t in ts if t in df.columns]]
        for name, ts in list(GROUPS.items()) + [(t, [t]) for t in S2.TYPES[1:]]:
            den = cols(piv["n"], ts)
            add("recall_anom", name, cols(piv["n_pred_anom"], ts), den); add("type_acc", name, cols(piv["n_type_ok"], ts), den); add("class_acc", name, cols(piv["n_class_ok"], ts), den)
            add("capture", name, den, cols(n_all, ts))
        add("false_pos", "normal", cols(piv["n_pred_anom"], ["normal"]), cols(piv["n"], ["normal"]))
for (model, rate), h in H.groupby(["model", "rate"]):
    pids = np.array(sorted(h.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    P = np.zeros((len(pids), 200)); N = np.zeros((len(pids), 200)); ix = {p: i for i, p in enumerate(pids)}
    for r in h.itertuples(): (P if r.pos else N)[ix[r.pid], min(r.b, 199)] += r.n
    def auc(p, n): cn = np.cumsum(n) - n; return (p * (cn + 0.5 * n)).sum() / max(p.sum() * n.sum(), 1)
    est = auc(P.sum(0), N.sum(0)); bs = [auc(w @ P, w @ N) for w in W[:500]]
    rows.append(dict(model=model, rate=rate, subset="all", metric="auroc", group="anomalous_vs_normal", estimate=est, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), n=int(P.sum() + N.sum()), n_persons=len(pids)))
Sm = pd.DataFrame(rows); Sm.to_csv("results/stage2_summary.csv", index=False)
pd.set_option("display.width", 250); f = lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}]"; Sm["v"] = Sm.apply(f, axis=1)
for rate in (5, 15):
    for m in ("type_acc", "recall_anom", "class_acc"):
        t = Sm[(Sm.rate == rate) & (Sm.metric == m) & (Sm.group == "anomalous_ex_drift")]
        print(f"\nrate {rate}, {m}, anomalous windows excluding drift"); print(t.pivot_table(index="subset", columns="model", values="v", aggfunc="first").to_string())
    print("\nfalse positive / auroc, all windows"); print(Sm[(Sm.rate == rate) & (Sm.subset == "all") & Sm.metric.isin(["false_pos", "auroc"])].pivot_table(index="metric", columns="model", values="v", aggfunc="first").to_string())
