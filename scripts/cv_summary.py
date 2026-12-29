"""Pool the per-fold stage-1 results (deployed thresholds from validation) over all CV-tested persons."""
import sys; sys.path.insert(0, ".")
import pandas as pd
from src import bootstrap as Bo
PS = pd.concat([pd.read_csv(f"results/cv/fold{k}/stage1_per_series.csv").assign(fold=k) for k in range(5)], ignore_index=True)
CI = Bo.boot_ci(PS.drop(columns=["fold"]), ["sampling_min", "method"], Bo.EVENT_METRICS); CI.to_csv("results/cv/stage1_ci_pooled.csv", index=False)
f = lambda r: f"{r.estimate:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]"; CI["v"] = CI.apply(f, axis=1); M = ["event_recall", "false_alarms_per_day", "precision"]
print(CI[CI.metric.isin(M)].pivot_table(index=["sampling_min", "method"], columns="metric", values="v", aggfunc="first")[M].to_string())
per = PS.groupby(["fold", "sampling_min", "method"])[["n_events", "n_det", "n_eps", "true_eps", "days"]].sum().reset_index()
per["recall"] = per.n_det / per.n_events; per["fa_per_day"] = (per.n_eps - per.true_eps) / per.days; per.to_csv("results/cv/stage1_by_fold.csv", index=False)
print(per[per.method == "cutoff"].round(3).to_string())
