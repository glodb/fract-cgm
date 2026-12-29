"""E32 step 1d - closed-loop marking per MetaboNet source from the file's own columns insulin_delivery_modality / insulin_delivery_algorithm (CGM rows, person level), plus the PEDAP check (insulin vs bolus where basal is missing).
Output results/e32_closed_loop_by_source.csv (per source: persons, share of persons by modality value, algorithm values)."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, pyarrow.parquet as pq
pf = pq.ParquetFile("experiment_data/metabonet_public.parquet"); P = []; pe = []
for i in range(pf.num_row_groups):
    d = pf.read_row_group(i, columns=["id", "CGM", "insulin_delivery_modality", "insulin_delivery_algorithm", "insulin_delivery_device", "basal", "bolus", "insulin", "source_file"]).to_pandas(); d = d[d.CGM.notna()]
    d["source"] = d.source_file.astype(str)
    for c in ("insulin_delivery_modality", "insulin_delivery_algorithm", "insulin_delivery_device"): d[c] = d[c].astype(object).where(d[c].notna(), "NA").astype(str)
    P.append(d.groupby(["source", "id", "insulin_delivery_modality", "insulin_delivery_algorithm"], observed=True).size().reset_index(name="rows"))
    x = d[(d.source == "PEDAP") & d.basal.isna() & d.insulin.notna()]
    if len(x): pe.append(((x.insulin - x.bolus.fillna(0)).abs() < 1e-6).mean())
P = pd.concat(P).groupby(["source", "id", "insulin_delivery_modality", "insulin_delivery_algorithm"], as_index=False).rows.sum()
rows = []
for s, g in P.groupby("source"):
    tot = g.rows.sum(); mod = g.groupby("insulin_delivery_modality").rows.sum() / tot; alg = g.groupby("insulin_delivery_algorithm").rows.sum().sort_values(ascending=False)
    rows.append(dict(source=s, persons=g.id.nunique(), modality_share_rows="; ".join(f"{k}={v:.2f}" for k, v in mod.items()), algorithms="; ".join(f"{k}" for k in alg.index[:5])))
E = pd.DataFrame(rows); E.to_csv("results/e32_closed_loop_by_source.csv", index=False); pd.set_option("display.width", 250, "display.max_colwidth", 90); print(E.to_string(index=False)); print("PEDAP rows with basal missing: insulin == bolus share", np.mean(pe) if pe else None)
