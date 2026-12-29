"""Step 3: data/splits/{days,assignments}.parquet + summary.md (counts per protocol)."""
import os, sys
sys.path.insert(0, ".")
import pandas as pd
from src import splits as S

os.makedirs("data/splits", exist_ok=True)
days = S.build_day_table(); days.to_parquet("data/splits/days.parquet", index=False)
a = S.build_assignments(days); S.check_no_leakage(a)
a.to_parquet("data/splits/assignments.parquet", index=False)
elig = S.poisoning_eligible(days); elig.to_csv("data/splits/poisoning_eligible.csv", index=False)

L = ["# Splits summary", "", f"Day table: {len(days)} patient-device-days, {days.patient_id.nunique()} persons.",
     "Counts are patient-device-days (persons in brackets). '' = unused (too few days, buffer day, or other dataset).", ""]
for c in [c for c in a.columns if c.startswith("split")]:
    t = a.groupby(["dataset", c]).agg(days=("day", "size"), persons=("patient_id", "nunique")).reset_index()
    t = t[t[c] != ""].pivot(index="dataset", columns=c, values=["days", "persons"]).fillna(0).astype(int)
    t.columns = [f"{x}_{y}" for x, y in t.columns]
    L += [f"## {c}", "", t.to_markdown(), ""]
L += ["## Slow-poisoning test eligibility (>= 21 kept days)", "",
      elig.groupby("dataset").agg(persons=("patient_id", "size"), median_days=("kept_days", "median")).to_markdown(), ""]
open("data/splits/summary.md", "w").write("\n".join(L))
print("\n".join(L))
