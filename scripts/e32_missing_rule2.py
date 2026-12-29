"""E32 step 1c - checks behind the missing-vs-zero rule: (a) units: insulin vs basal+bolus per row (is 'basal' a per-interval amount or a U/h rate?), (b) co-missingness: share of rows with bolus missing among rows with basal missing and with basal present,
(c) share of rows where 'insulin' is recorded but basal is not. Output results/e32_missing_rule_checks.csv."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, pyarrow.parquet as pq
pf = pq.ParquetFile("experiment_data/metabonet_public.parquet"); A = {}
for i in range(pf.num_row_groups):
    d = pf.read_row_group(i, columns=["CGM", "basal", "bolus", "insulin", "source_file"]).to_pandas(); d = d[d.CGM.notna()]
    for s, g in d.groupby(d.source_file.astype(str)):
        a = A.setdefault(s, dict(n=0, bm_given_bam=[0, 0], bm_given_bap=[0, 0], ins_no_bas=0, ratio=[]))
        bam, bom = g.basal.isna(), g.bolus.isna(); a["n"] += len(g)
        a["bm_given_bam"] = [a["bm_given_bam"][0] + int((bam & bom).sum()), a["bm_given_bam"][1] + int(bam.sum())]; a["bm_given_bap"] = [a["bm_given_bap"][0] + int((~bam & bom).sum()), a["bm_given_bap"][1] + int((~bam).sum())]
        a["ins_no_bas"] += int((g.insulin.notna() & bam).sum()); m = g.basal.notna() & g.insulin.notna()
        if m.any(): a["ratio"].append((g.insulin[m] / (g.basal[m] + g.bolus[m].fillna(0)).replace(0, np.nan)).dropna().to_numpy()[:3000])
rows = []
for s, a in sorted(A.items()):
    r = np.concatenate(a["ratio"]) if a["ratio"] else np.array([np.nan])
    rows.append(dict(source=s, median_insulin_over_basal_plus_bolus=float(np.nanmedian(r)), bolus_missing_given_basal_missing=a["bm_given_bam"][0] / max(a["bm_given_bam"][1], 1), bolus_missing_given_basal_present=a["bm_given_bap"][0] / max(a["bm_given_bap"][1], 1), insulin_recorded_but_basal_missing=a["ins_no_bas"] / a["n"]))
E = pd.DataFrame(rows); E.to_csv("results/e32_missing_rule_checks.csv", index=False); pd.set_option("display.width", 220); print(E.round(3).to_string(index=False))
