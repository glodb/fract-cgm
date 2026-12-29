"""Read only. Uses the saved final test counts (results/final_test_counts.csv.gz, written by the single test pass); nothing is retrained or rescored, no existing file is changed.
5-min series, target 0.2, timeout off, the 78 test persons, event matching exactly as in results/final_table.csv (n_det = detected within 60 min).
Bootstrap = scripts/final_summary.py: persons resampled with replacement as multinomial weights, 2000 draws, rng seed protocol.BOOT_SEED, ONE set of weights for every method (so differences are paired).
Writes results/extra_checks/ten_types_without_frozen_hypo_naive_2026-12-28/{counts_by_type.csv, recall_summary.csv, RESULT.md} (aggregates only, no person ids)."""
import sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR
D = os.path.dirname(os.path.abspath(__file__)); C = pd.read_csv("results/final_test_counts.csv.gz"); C = C[(C.rate == 5) & (C.timeout == 0)]
M = {"FRACT": "cascade@0.2", "Stage 1 alone": "stage1_alone@0.2", "Kalman + chi-square": "kalman_chi2@0.2"}; SPECIAL = ["frozen", "hypo_masking_naive"]
pids = np.array(sorted(C.pid.unique())); assert len(pids) == 78
rng = np.random.default_rng(PR.BOOT_SEED); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)     # same draw as final_summary.py for rate 5
ci = lambda b: (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
def per_person(model, types):
    g = C[(C.model == model) & (C.type != "__fa__") & C.type.isin(types)]; ix = lambda s: s.reindex(pids).fillna(0).to_numpy()
    return ix(g.groupby("pid").n_events.sum()), ix(g.groupby("pid").n_det.sum())
ALL = sorted(set(C[C.type != "__fa__"].type)); assert len(ALL) == 12, ALL; TEN = [t for t in ALL if t not in SPECIAL]
store, rows, cnt = {}, [], []
for name, model in M.items():
    for set_name, types in (("all 12 types", ALL), ("10 types (without frozen, hypo_masking_naive)", TEN), ("frozen + hypo_masking_naive", SPECIAL)):
        n, k = per_person(model, types); boot = (W @ k) / np.maximum(W @ n, 1e-9); store[(name, set_name)] = (boot, k.sum() / n.sum())
        rows.append(dict(method=name, types=set_name, events=int(n.sum()), caught=int(k.sum()), recall=k.sum() / n.sum(), lo=ci(boot)[0], hi=ci(boot)[1]))
    for t in ALL:
        n, k = per_person(model, [t]); cnt.append(dict(method=name, type=t, events=int(n.sum()), caught=int(k.sum())))
R = pd.DataFrame(rows); pd.DataFrame(cnt).to_csv(f"{D}/counts_by_type.csv", index=False)
diffs = []
for ref in ("Kalman + chi-square", "Stage 1 alone"):
    for set_name in ("all 12 types", "10 types (without frozen, hypo_masking_naive)"):
        a, b = store[("FRACT", set_name)], store[(ref, set_name)]; d = a[0] - b[0]; diffs.append(dict(difference=f"FRACT minus {ref}", types=set_name, diff=a[1] - b[1], lo=ci(d)[0], hi=ci(d)[1]))
Df = pd.DataFrame(diffs); pd.concat([R, Df.rename(columns={"difference": "method"})], ignore_index=True).to_csv(f"{D}/recall_summary.csv", index=False)
chk = {m: R[(R.method == m) & (R.types == "all 12 types")].recall.iloc[0] for m in M}; ft = pd.read_csv("results/final_table.csv", dtype={"operating_point": str}); ft = ft[(ft.sampling_min == 5) & (ft.timeout == 0) & (ft.operating_point == "0.2")].set_index("method")
ok = {m: abs(chk[m] - ft.loc[k, "recall60"]) < 1e-12 for m, k in (("FRACT", "cascade"), ("Stage 1 alone", "stage1_alone"), ("Kalman + chi-square", "kalman_chi2"))}
okci = all(abs(R[(R.method == m) & (R.types == "all 12 types")].lo.iloc[0] - ft.loc[k, "recall60_lo"]) < 1e-12 and abs(R[(R.method == m) & (R.types == "all 12 types")].hi.iloc[0] - ft.loc[k, "recall60_hi"]) < 1e-12 for m, k in (("FRACT", "cascade"), ("Stage 1 alone", "stage1_alone"), ("Kalman + chi-square", "kalman_chi2")))
f = lambda r: f"{r.recall:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
L = ["# Recall on 10 types, without frozen and hypo_masking_naive (read only, 5 min, target 0.2, timeout off, 78 test persons)", "",
     "Source: `results/final_test_counts.csv.gz` (saved alarms of the single test pass), matching as in `final_table.csv` (detected within 60 min). Bootstrap: persons resampled, 2,000 draws, seed %d, same weights for all methods (as `scripts/final_summary.py`). Nothing retrained or rescored." % PR.BOOT_SEED, "",
     f"**Check against the final table (all 12 types):** FRACT {chk['FRACT']:.3f}, Stage 1 alone {chk['Stage 1 alone']:.3f}, Kalman {chk['Kalman + chi-square']:.3f}; identical to `final_table.csv` recall60 (to 1e-12): {all(ok.values())}; identical 95% intervals: {okci}.", "",
     "## Events caught (detected within 60 min)", "", "| Method | all 12 types | of which frozen | of which hypo_masking_naive | frozen + naive together | other 10 types |", "|---|---|---|---|---|---|"]
cn = pd.DataFrame(cnt).set_index(["method", "type"])
for m in M:
    a = R[(R.method == m) & (R.types == "all 12 types")].iloc[0]; s = R[(R.method == m) & (R.types == "frozen + hypo_masking_naive")].iloc[0]; t10 = R[(R.method == m) & (R.types.str.startswith("10"))].iloc[0]
    L.append(f"| {m} | {a.caught:,} of {a.events:,} | {cn.loc[(m,'frozen'),'caught']} of {cn.loc[(m,'frozen'),'events']} | {cn.loc[(m,'hypo_masking_naive'),'caught']} of {cn.loc[(m,'hypo_masking_naive'),'events']} | {s.caught:,} of {s.events:,} | {t10.caught:,} of {t10.events:,} |")
L += ["", "## Recall (95% person-level bootstrap interval)", "", "| Method | all 12 types | 10 types without frozen and hypo_masking_naive | frozen + hypo_masking_naive |", "|---|---|---|---|"]
for m in M: L.append(f"| {m} | " + " | ".join(f(R[(R.method == m) & (R.types == s)].iloc[0]) for s in ("all 12 types", "10 types (without frozen, hypo_masking_naive)", "frozen + hypo_masking_naive")) + " |")
L += ["", "## Paired differences (same bootstrap draws)", "", "| Difference | all 12 types | 10 types |", "|---|---|---|"]
for ref in ("Kalman + chi-square", "Stage 1 alone"):
    x = Df[Df.difference == f"FRACT minus {ref}"]; L.append(f"| FRACT minus {ref} | " + " | ".join(f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in x.itertuples()) + " |")
L += ["", "The 10 types are: " + ", ".join(TEN) + ".", "`counts_by_type.csv` has caught/events for every type and method; `recall_summary.csv` the numbers above."]
open(f"{D}/RESULT.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
