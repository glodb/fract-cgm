# E32 insulin rule: missing vs zero (decided 2026-12-21, before any feature is built)

Evidence: `results/e32_missing_rule_evidence.csv`, `results/e32_missing_rule_checks.csv`, `results/e32_source_table.csv` (all from `scripts/e32_missing_rule*.py`, `e32_closed_loop.py`).
MetaboNet paper (arXiv 2601.11505, Sec. 2.3): missing values are "inherent and preserved"; "zero values and missing entries for carbohydrate intake and insulin delivery are not unambiguously distinguishable"; the paper does not describe basal missing values or map sources to closed-loop. So the rule rests on the data, not on the documentation.

Units: in every source `insulin` = `basal` + `bolus` (median ratio 1.00) and is the amount in U delivered in each 5-min interval; `basal` is NOT a U/h rate. All sources are therefore on one scale (adult median 32-49 U/day; PEDAP 10 U/day, paediatric).

Rule (applied to every source, per CGM row):
1. Basal recorded = pump running. Basal missing = missing data, never zero. Row gets `insulin_missing = 1`.
2. Bolus missing while basal is recorded = no bolus = 0. Evidence: in sparse-bolus sources (AZT1D, HUPA-UCM, ShanghaiT1DM, T1D-UOM) 92-99% of rows with basal have no bolus value; in dense sources (DCLP3, DCLP5, IOBP2, Loop, ReplaceBG, OhioT1DM, SIESTA, Flair, PEDAP) bolus has explicit zeros and is missing with basal present on only 0-1.7% of rows; bolus is missing together with basal in 80-99.9% of the missing rows (DCLP3, DCLP5, Loop, ReplaceBG), so those are missing data and caught by rule 1.
3. Insulin-total-only sources (BrisT1D, CTR3): no basal/bolus fields; `insulin` NaN = missing.
4. PEDAP: where basal is missing, `insulin` equals bolus on 100% of rows, so the total omits the basal part there; those rows are `insulin_missing = 1` by rule 1 (PEDAP usable days therefore 54%, not 100%).
5. No zero filling of missing rows; features use the flag. A person-day is usable with >= 70% non-missing insulin rows; others are dropped from E32 and logged (`results/e32_source_table.csv`).
6. Carbs: NaN = not logged. Sources without carbs (DCLP3, DCLP5, Flair, IOBP2, SIESTA, ShanghaiT1DM) get `carbs_missing = 1` for every row; carbs enter only the carb variants, the insulin-only variant is the main one.

Closed-loop marking (file columns insulin_delivery_modality / insulin_delivery_algorithm, `results/e32_closed_loop_by_source.csv`):
- AID in the file: AZT1D (Control-IQ), CTR3, DCLP3 (Control-IQ), DCLP5 (89% AID Control-IQ, 11% SAP Basal-IQ), Flair (780G / SmartGuard), IOBP2 (iLet), Loop (LoopAlgorithm), PEDAP (Control-IQ); BrisT1D 6% AID.
- Your list (DCLP3, DCLP5, Flair, IOBP2, Loop, PEDAP) is recorded as `closed_loop_user_list`; the file additionally marks AZT1D and CTR3 as AID, recorded as `closed_loop_per_file_columns`. Not AID: HUPA-UCM, OhioT1DM, ReplaceBG, SIESTA, ShanghaiT1DM, T1D-UOM.
- Meaning for the caveat: in these sources the controller dosed from the CGM trace, so recorded insulin followed the TRUE glucose; injected attacks do not change it. The gain from insulin features on injected attacks is an upper bound.

## Paper claims checked against the PDF (related_papers/R16c_MetaboNet.pdf, Wolff et al., MetaboNet)
Verified verbatim (Section 2.3, "Data processing"; PDF text lines 302-306):
- "As the dataset represents real-world data, missing values are inherent and preserved, leaving downstream users to select an appropriate imputation strategy."
- "Users should be aware that zero values and missing entries for carbohydrate intake and insulin delivery are not unambiguously distinguishable, as zeros may represent missing data and missing entries may correspond to no delivery."
Note: the ambiguity runs BOTH ways (zeros may be missing; missing may be no delivery). An earlier summary of this passage was one-sided; use the full sentence. The paper says nothing separate about basal missing values, so rules 1-2 above are our design choice supported by the data checks, not a statement from the paper.
Also verified: insulin is "reported in absolute insulin units", rates converted to "the absolute amount delivered within each 5-minute time interval" (Sec. 2.3); `insulin_delivery_modality` takes the values MDI, SAP or AID; ShanghaiT1DM is 15-min (33% coverage on the 5-min grid); the benchmark appendix imputes carbs and bolus (and basal/bolus doses within the interval) with zero.
The paper does NOT classify sources as closed-loop; our marking comes from the file's modality column.

## Decisions for the paper (2026-12-21)
- Insulin sensitivity in E32 is a rule of thumb, ISF = 1800 / TDD (TDD from the person's earlier usable days only). It was not fitted per person; because insulin features were not adopted, no refit is planned. Say so in the text.
- Quote the MetaboNet passage in full, both directions: "zero values and missing entries for carbohydrate intake and insulin delivery are not unambiguously distinguishable, as zeros may represent missing data and missing entries may correspond to no delivery." (Wolff et al., MetaboNet, Sec. 2.3, PDF p. 5), not the shortened form.
- E32 is reported as a negative result: insulin features gave no gain on AID sources and at most a small, uncertain gain on open-loop sources.
