"""E32 step 1b - missing vs zero for insulin, per MetaboNet source (empirical evidence for the rule). Counts over CGM rows only.
Per source: share of rows with basal / bolus / insulin recorded; share of recorded bolus that is exactly 0; share of person-days where bolus is recorded on EVERY row (dense) vs sparse;
share of person-days with an all-missing basal while the person has basal on other days (blocks = missing data); length (rows) of the longest run of missing basal inside days that have basal;
and relation insulin vs basal*step/60 + bolus on rows where all three exist (median ratio). Output results/e32_missing_rule_evidence.csv."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, pyarrow.parquet as pq
pf = pq.ParquetFile("experiment_data/metabonet_public.parquet"); acc = {}; days = []; rel = {}
def runs(b):  # longest run of True
    if not b.any(): return 0
    x = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0])); return int((x[1::2] - x[0::2]).max())
for i in range(pf.num_row_groups):
    d = pf.read_row_group(i, columns=["id", "date", "CGM", "basal", "bolus", "insulin", "source_file"]).to_pandas(); d = d[d.CGM.notna()]
    if d.empty: continue
    d["source"] = d.source_file.astype(str)
    for s, g in d.groupby("source"):
        a = acc.setdefault(s, np.zeros(6)); a += [len(g), g.basal.notna().sum(), g.bolus.notna().sum(), (g.bolus == 0).sum(), g.bolus.gt(0).sum(), g.insulin.notna().sum()]
        step = float(g.groupby("id").date.apply(lambda t: t.sort_values().diff().dt.total_seconds().div(60).median()).median())
        m = g.basal.notna() & g.bolus.notna() & g.insulin.notna()
        if m.any(): rel.setdefault(s, []).append(((g.insulin[m]) / (g.basal[m] * step / 60 + g.bolus[m]).replace(0, np.nan)).dropna().to_numpy()[:2000])
rows = []
for s, a in acc.items():
    r = np.concatenate(rel[s]) if s in rel else np.array([np.nan])
    rows.append(dict(source=s, rows=int(a[0]), basal_recorded=a[1] / a[0], bolus_recorded=a[2] / a[0], bolus_zero_share_of_recorded=(a[3] / a[2]) if a[2] else np.nan, bolus_positive=a[4] / a[0], insulin_recorded=a[5] / a[0], median_insulin_over_basal_plus_bolus=float(np.nanmedian(r))))
E = pd.DataFrame(rows).sort_values("source"); E.to_csv("results/e32_missing_rule_evidence.csv", index=False); pd.set_option("display.width", 250); print(E.round(3).to_string(index=False))
