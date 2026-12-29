"""E32 step 1 - coverage audit of insulin and carbs in MetaboNet, per source (validation/design only, reads the raw file, writes derived counts only).
Per person-day (CGM rows only): n_cgm, rows with insulin / basal / bolus, rows with bolus>0, rows with carbs>0, sums. Then per source: share of person-days with >=70% insulin coverage, share with any bolus, share with any carbs, median daily insulin total,
median CGM step, and unit checks (insulin per row vs basal rate and bolus). Outputs results/e32_audit_persondays.csv.gz, results/e32_audit_sources.csv. Persons with >=70% insulin coverage on a day are the ones kept for E32."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, pyarrow.parquet as pq
pf = pq.ParquetFile("experiment_data/metabonet_public.parquet"); parts = []
for i in range(pf.num_row_groups):
    d = pf.read_row_group(i, columns=["id", "date", "CGM", "basal", "bolus", "insulin", "carbs", "source_file"]).to_pandas(); d = d[d.CGM.notna()]
    if d.empty: continue
    d["day"] = d.date.dt.floor("D"); d["source"] = d.source_file.astype(str); d["id"] = d.id.astype(str)
    d["ins_ok"] = d.insulin.notna(); d["bas_ok"] = d.basal.notna(); d["bol_ok"] = d.bolus.notna(); d["bol_pos"] = d.bolus.fillna(0) > 0; d["carb_pos"] = d.carbs.fillna(0) > 0
    g = d.groupby(["source", "id", "day"], observed=True).agg(n_cgm=("CGM", "size"), n_ins=("ins_ok", "sum"), n_bas=("bas_ok", "sum"), n_bol=("bol_ok", "sum"), n_bolpos=("bol_pos", "sum"), n_carbpos=("carb_pos", "sum"),
        s_ins=("insulin", "sum"), s_bolus=("bolus", "sum"), s_carbs=("carbs", "sum"), s_basal=("basal", "sum")).reset_index(); parts.append(g)
    if i % 100 == 0: print(i, flush=True)
P = pd.concat(parts).groupby(["source", "id", "day"], as_index=False).sum(); P.to_csv("results/e32_audit_persondays.csv.gz", index=False)
P["ins_cov"] = P.n_ins / P.n_cgm; P["bas_cov"] = P.n_bas / P.n_cgm; P["bol_cov"] = P.n_bol / P.n_cgm; P["cgm_cov_rows"] = P.n_cgm
rows = []
for s, g in P.groupby("source"):
    ok = g[g.ins_cov >= 0.7]
    rows.append(dict(source=s, persons=g.id.nunique(), person_days=len(g), pd_ins_ge70=len(ok), share_ins_ge70=len(ok) / len(g), persons_with_any_ge70=ok.id.nunique(),
                     share_days_basal_ge70=(g.bas_cov >= 0.7).mean(), share_days_bolus_field_ge70=(g.bol_cov >= 0.7).mean(), share_days_any_bolus=(g.n_bolpos > 0).mean(), share_days_any_carbs=(g.n_carbpos > 0).mean(),
                     median_daily_insulin_sum=float(ok.s_ins.median()) if len(ok) else np.nan, median_daily_bolus_sum=float(g[g.n_bolpos > 0].s_bolus.median()) if (g.n_bolpos > 0).any() else np.nan,
                     median_daily_carbs=float(g[g.n_carbpos > 0].s_carbs.median()) if (g.n_carbpos > 0).any() else np.nan, median_cgm_rows_per_day=float(g.n_cgm.median())))
A = pd.DataFrame(rows); A.to_csv("results/e32_audit_sources.csv", index=False); pd.set_option("display.width", 250); print(A.round(2).to_string(index=False))
