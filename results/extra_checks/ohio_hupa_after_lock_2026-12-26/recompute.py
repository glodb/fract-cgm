"""EXTRA CHECK MADE AFTER THE LOCK (2026-12-26). Not part of the locked result. Reads only results/final_test_counts.csv.gz (the saved per-person alarm counts of the locked test pass),
data/splits/assignments.parquet and the same person-pick function; retrains nothing, changes no threshold. Recomputes the 5-min table of scripts/final_summary.py (same formulas, same bootstrap:
2000 patient-level draws, seed 0) for three person sets: all 78, without the 2 OhioT1DM test persons, without the 2 OhioT1DM and 3 HUPA-UCM test persons.
Output: this folder only."""
import sys, os; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR, evalset as ES
OUT = "results/extra_checks/ohio_hupa_after_lock_2026-12-26"
C = pd.read_csv("results/final_test_counts.csv.gz"); C = C[C.rate == 5]
a = pd.read_parquet("data/splits/assignments.parquet"); T = ES.pick_persons(a, PR.SPLIT, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED)
src_of = dict(zip(T.patient_id.astype(str), T.source)); ohio = sorted(p for p in C.pid.astype(str).unique() if src_of.get(p) == "OhioT1DM" and p.startswith("OhioT1DM")); hupa = sorted(p for p in C.pid.astype(str).unique() if src_of.get(p) == "HUPA-UCM" and p.startswith("HUPA"))
C["pid"] = C.pid.astype(str); print("5-min test persons", C.pid.nunique(), "ohio", ohio, "hupa", hupa)
SETS = {"all_78": [], "without_2_Ohio": ohio, "without_2_Ohio_3_HUPA": ohio + hupa}
ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5)); rows = []
for name, drop in SETS.items():
    cr = C[~C.pid.isin(drop)]; pids = np.array(sorted(cr.pid.unique())); rng = np.random.default_rng(PR.BOOT_SEED); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    for (m, tmo), g in cr.groupby(["model", "timeout"]):
        ev = g[g.type != "__fa__"]; f = g[g.type == "__fa__"]; ix = lambda s: s.reindex(pids).fillna(0).to_numpy()
        n, k, e, d = ix(ev.groupby("pid").n_events.sum()), ix(ev.groupby("pid").n_det.sum()), ix((f.n_eps - f.true_eps).groupby(f.pid).sum()), ix(f.groupby("pid").days.sum())
        b = lambda num, den: (W @ num) / np.maximum(W @ den, 1e-9); method, _, tg = m.partition("@")
        rows.append(dict(person_set=name, n_persons=len(pids), method=method, operating_point=tg, timeout=int(tmo), recall60=k.sum() / max(n.sum(), 1), recall60_lo=ci(b(k, n))[0], recall60_hi=ci(b(k, n))[1],
                         fa_per_day=e.sum() / max(d.sum(), 1e-9), fa_lo=ci(b(e, d))[0], fa_hi=ci(b(e, d))[1], n_events=int(n.sum())))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/recompute_5min.csv", index=False)
# check: the all_78 rows must reproduce the locked table
L = pd.read_csv("results/final_table.csv", dtype={"operating_point": str}); L = L[L.sampling_min == 5]
M = R[R.person_set == "all_78"].merge(L, on=["method", "operating_point", "timeout"], suffixes=("", "_locked"))
bad = M[(abs(M.recall60 - M.recall60_locked) > 1e-9) | (abs(M.fa_per_day - M.fa_per_day_locked) > 1e-9) | (abs(M.recall60_lo - M.recall60_lo_locked) > 1e-9) | (abs(M.fa_hi - M.fa_hi_locked) > 1e-9)]
print("reproduces locked final_table.csv for all_78:", len(M), "rows compared,", len(bad), "differ"); open(f"{OUT}/reproduction_check.txt", "w").write(f"all_78 rows compared with results/final_table.csv (5 min): {len(M)}; differing (recall, FA, CI ends, tolerance 1e-9): {len(bad)}\n")
