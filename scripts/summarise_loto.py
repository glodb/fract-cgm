"""Bootstrap tables for the unseen-type test (reads results/loto_counts.csv from run_loto.py).
Patient-level bootstrap (2000 draws, src/protocol.py seed), paired across models (same patient weights).
Per held-out type h, sampling rate and target false-alarm level:
  heldout_recall   recall on h: leave-out model, all-types model, difference (paired), rules-only reference (no threshold, label-free)
  overall          recall on all types, on all types except h, and false alarms/day: leave-out vs all-types model (+ differences)
Outputs results/loto_heldout.csv, results/loto_overall.csv."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import protocol as PR

C = pd.read_csv("results/loto_counts.csv"); TH = pd.read_csv("results/loto_thresholds.csv")
REMOVED = {"bias": ["bias"], "ramp": ["ramp"], "replay": ["replay"], "delay": ["delay"], "stealthy_meal": ["stealthy_meal"],
           "hypo_masking": ["hypo_masking", "hypo_masking_naive"], "hypo_masking_real_only": ["hypo_masking"],
           "pisa": ["pisa"], "frozen": ["frozen"], "noise_spike": ["noise_spike"]}
REPORT = dict(REMOVED); REPORT["hypo_masking_real_only"] = ["hypo_masking"]
ALLT = sorted(t for t in C.type.unique() if t != "__fa__")
rng = np.random.default_rng(PR.BOOT_SEED)
held_rows, over_rows = [], []

def piv(g, pids):
    p = g.groupby(["pid", "type"])[["n_events", "n_det", "n_eps", "true_eps", "days"]].sum()
    n = p["n_events"].unstack("type").reindex(pids).fillna(0.0); d = p["n_det"].unstack("type").reindex(pids).fillna(0.0)
    fa = p.xs("__fa__", level="type").reindex(pids).fillna(0.0)
    return n, d, fa

def rec(n, d, types, W):
    cols = [t for t in types if t in n.columns]; nn = n[cols].sum(1).to_numpy(); dd = d[cols].sum(1).to_numpy()
    return (W @ dd) / np.maximum(W @ nn, 1), dd.sum() / max(nn.sum(), 1), int(nn.sum())

def fa_of(fa, W):
    e = fa.n_eps.to_numpy() - fa.true_eps.to_numpy(); days = fa.days.to_numpy()
    return (W @ e) / np.maximum(W @ days, 1), e.sum() / max(days.sum(), 1)

ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))
for step in (5, 15):
    cs = C[C.sampling_min == step]; pids = np.array(sorted(cs.pid.unique()))
    W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    n_r, d_r, fa_r = piv(cs[cs.model == "rules_only"], pids)
    for target in (0.3, 0.5):
        n_a, d_a, fa_a = piv(cs[(cs.model == "all_types") & (cs.target_fa == target)], pids)
        for h, rem in REMOVED.items():
            if h not in set(cs.model): continue
            n_h, d_h, fa_h = piv(cs[(cs.model == h) & (cs.target_fa == target)], pids)
            held = REPORT[h]; others = [t for t in ALLT if t not in held]
            for part, types in [("held_out", held)] + ([(f"held_out:{t}", [t]) for t in held] if len(held) > 1 else []):
                bl, pl, nev = rec(n_h, d_h, types, W); ba, pa, _ = rec(n_a, d_a, types, W); br, pr_, _ = rec(n_r, d_r, types, W)
                if nev == 0: continue
                dd = bl - ba
                held_rows.append(dict(sampling_min=step, target_fa=target, heldout=h, part=part, n_events=nev,
                                      recall_leaveout=pl, lo_ci_low=ci(bl)[0], lo_ci_high=ci(bl)[1],
                                      recall_alltypes=pa, all_ci_low=ci(ba)[0], all_ci_high=ci(ba)[1],
                                      diff=pl - pa, diff_ci_low=ci(dd)[0], diff_ci_high=ci(dd)[1],
                                      recall_rules_only=pr_, rules_ci_low=ci(br)[0], rules_ci_high=ci(br)[1]))
            for gname, types in [("ALL", ALLT), ("other_types", others), ("ALL_ex_dropout", [t for t in ALLT if t != "dropout"])]:
                bl, pl, _ = rec(n_h, d_h, types, W); ba, pa, _ = rec(n_a, d_a, types, W); dd = bl - ba
                over_rows.append(dict(sampling_min=step, target_fa=target, heldout=h, group=gname, recall_leaveout=pl, lo_ci_low=ci(bl)[0], lo_ci_high=ci(bl)[1],
                                      recall_alltypes=pa, diff=pl - pa, diff_ci_low=ci(dd)[0], diff_ci_high=ci(dd)[1]))
            fl, pfl = fa_of(fa_h, W); fa_, pfa = fa_of(fa_a, W); dd = fl - fa_
            over_rows.append(dict(sampling_min=step, target_fa=target, heldout=h, group="FA_per_day", recall_leaveout=pfl, lo_ci_low=ci(fl)[0], lo_ci_high=ci(fl)[1],
                                  recall_alltypes=pfa, diff=pfl - pfa, diff_ci_low=ci(dd)[0], diff_ci_high=ci(dd)[1]))
    fr, pfr = fa_of(fa_r, W)
    over_rows.append(dict(sampling_min=step, target_fa=0.0, heldout="rules_only", group="FA_per_day", recall_leaveout=pfr, lo_ci_low=ci(fr)[0], lo_ci_high=ci(fr)[1]))
H = pd.DataFrame(held_rows); O = pd.DataFrame(over_rows)
H.to_csv("results/loto_heldout.csv", index=False); O.to_csv("results/loto_overall.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
f = lambda v, l, h: f"{v:.2f} [{l:.2f},{h:.2f}]"
for step in (5, 15):
    for target in (0.3, 0.5):
        h = H[(H.sampling_min == step) & (H.target_fa == target)].copy()
        h["leave-out"] = [f(*x) for x in zip(h.recall_leaveout, h.lo_ci_low, h.lo_ci_high)]
        h["all-types"] = [f(*x) for x in zip(h.recall_alltypes, h.all_ci_low, h.all_ci_high)]
        h["diff"] = [f"{d:+.2f} [{l:+.2f},{u:+.2f}]" for d, l, u in zip(h["diff"], h.diff_ci_low, h.diff_ci_high)]
        h["rules-only"] = [f(*x) for x in zip(h.recall_rules_only, h.rules_ci_low, h.rules_ci_high)]
        print(f"\n== {step} min, {target} FA/day: recall on the held-out type ==")
        print(h[["heldout", "part", "n_events", "leave-out", "all-types", "diff", "rules-only"]].to_string(index=False))
        o = O[(O.sampling_min == step) & (O.target_fa == target) & O.group.isin(["ALL_ex_dropout", "FA_per_day"])]
        print(o.assign(lo=[f(*x) for x in zip(o.recall_leaveout, o.lo_ci_low, o.lo_ci_high)], d=[f"{d:+.3f}" for d in o["diff"]])[["heldout", "group", "lo", "recall_alltypes", "d"]].to_string(index=False))
