"""E32 step 2: per-person insulin/carbs timeline from the raw MetaboNet file, for persons with role train or val ONLY (test persons are not read here), applying the missing rule of results/e32_insulin_rule.md.
Persons read: training persons (24 per source, seed 0), validation group 0, DEV1 (validation group 1) and DEV3 (training-role group 3, never trained on). Output data/interim/e32/insulin.parquet: patient_id ('<source>_<id>'), timestamp (5-min grid as in the raw file), ins (U in the interval; 0 where missing), ins_missing (bool), carbs (g; 0 where none), has_carb_field (source logs carbs),
cgm_present. Rows are kept even without CGM, so insulin before/between CGM readings is available to the past-only features."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, pyarrow.parquet as pq
from src import protocol as PR
from src import evalset as ES
a = pd.read_parquet("data/splits/assignments.parquet"); SPL = PR.SPLIT
G = [ES.pick_persons_group(a, SPL, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 0), ES.pick_persons_group(a, SPL, "val", 8, PR.VAL_PICK_SEED, 0), ES.pick_persons_group(a, SPL, "val", 8, PR.VAL_PICK_SEED, 1), ES.pick_persons_group(a, SPL, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 3),
     # E33 (stage-2 insulin check): FILT persons (train group 1) and the fresh decision persons (train groups 4, 5; val groups 3, 4); still no test person
     ES.pick_persons_group(a, SPL, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1), ES.pick_persons_group(a, SPL, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 4), ES.pick_persons_group(a, SPL, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 5),
     ES.pick_persons_group(a, SPL, "val", 8, PR.VAL_PICK_SEED, 3), ES.pick_persons_group(a, SPL, "val", 8, PR.VAL_PICK_SEED, 4)]
keep = set(pd.concat(G).query("dataset == 'metabonet'").patient_id)      # exactly the E32 training, validation and DEV1 persons; no test person
INS_ONLY = {"BrisT1D", "CTR3"}; NO_CARBS = {"DCLP3", "DCLP5", "Flair", "IOBP2", "SIESTA"}
pf = pq.ParquetFile("experiment_data/metabonet_public.parquet"); parts = []
for i in range(pf.num_row_groups):
    d = pf.read_row_group(i, columns=["id", "date", "CGM", "basal", "insulin", "carbs", "source_file"]).to_pandas(); src = d.source_file.astype(str); pid = src + "_" + d.id.astype(str)
    d = d[pid.isin(keep)].copy()
    if d.empty: continue
    d["patient_id"] = pid[d.index]; s = src[d.index]; ins_only = s.isin(INS_ONLY)
    miss = np.where(ins_only, d.insulin.isna(), d.basal.isna())            # rule: basal missing = missing data (insulin-total-only sources: total missing)
    d["ins"] = np.where(miss, 0.0, d.insulin.fillna(0.0)); d["ins_missing"] = miss; d["carbs"] = d.carbs.fillna(0.0); d["has_carb_field"] = ~s.isin(NO_CARBS); d["cgm_present"] = d.CGM.notna()
    parts.append(d[["patient_id", "date", "ins", "ins_missing", "carbs", "has_carb_field", "cgm_present"]].rename(columns={"date": "timestamp"}))
    if i % 100 == 0: print(i, len(keep), flush=True)
T = pd.concat(parts); T = T.groupby(["patient_id", "timestamp"], as_index=False).agg(ins=("ins", "sum"), ins_missing=("ins_missing", "max"), carbs=("carbs", "sum"), has_carb_field=("has_carb_field", "max"), cgm_present=("cgm_present", "max"))
T.sort_values(["patient_id", "timestamp"]).to_parquet("data/interim/e32/insulin.parquet", index=False); print(len(T), T.patient_id.nunique())
