"""E33 summary and PRE-DECLARED decision: adopt insulin in stage 2 only if the gain of A1 over A0 in event recall at 0.2 false alarms/day has a 95% patient-bootstrap CI entirely above zero (fresh decision persons, mean over 3 XGBoost seeds,
equal-false-alarm comparison by interpolation along each arm's threshold curve; same person weights for all arms). Also reported: 0.1 and 0.5 FA/day, AID vs open-loop persons, A2 (insulin + carbs; cannot trigger adoption), per-type recall at 0.2.
Outputs results/e33_gain.csv, results/e33_per_type.csv, results/e33_decision.json; variants appended to results/variant_log_all.csv."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
AID = {"DCLP3", "DCLP5", "Flair", "IOBP2", "Loop", "PEDAP", "AZT1D", "CTR3"}; TARGETS = (0.1, 0.2, 0.5); NB = 1000
C = pd.read_csv("results/e33_counts.csv.gz"); C["mode"] = np.where(C.pid.str.split("_").str[0].isin(AID), "AID", "open"); rng = np.random.default_rng(33); ARMS = ["A0", "A1", "A2"]; SEEDS = sorted(C.seed.unique()); G = int(C.g.max()) + 1
def arrays(c, pids, arm, seed):
    x = c[(c.arm == arm) & (c.seed == seed)]; ix = {p: i for i, p in enumerate(pids)}; ev, de, fa, dy = (np.zeros((G, len(pids))) for _ in range(4))
    for g, gg in x.groupby("g"):
        e = gg[gg.type != "__fa__"]; f = gg[gg.type == "__fa__"]; r = f.pid.map(ix).to_numpy(); fa[g, r] = f.fa.to_numpy(); dy[g, r] = f.days.to_numpy()
        rr = e.groupby("pid")[["n_events", "n_det"]].sum(); k = rr.index.map(ix).to_numpy(); ev[g, k] = rr.n_events.to_numpy(); de[g, k] = rr.n_det.to_numpy()
    return ev, de, fa, dy
def rec_at(W, ev, de, fa, dy):
    rec = (W @ de.T) / np.maximum(W @ ev.T, 1e-9); f = (W @ fa.T) / np.maximum(W @ dy.T, 1e-9); out = np.zeros((len(W), len(TARGETS))); cl = np.zeros(len(TARGETS))
    for i in range(len(W)):
        o = np.argsort(f[i], kind="stable"); out[i] = np.interp(TARGETS, f[i][o], rec[i][o]); cl += (np.array(TARGETS) < f[i].min()) | (np.array(TARGETS) > f[i].max())
    return out, cl / len(W)
rows, trows = [], []
for mode in ("all", "AID", "open"):
    c = C if mode == "all" else C[C["mode"] == mode]; pids = sorted(c.pid.unique())
    if len(pids) < 3: continue
    W = np.vstack([np.ones(len(pids)), rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=NB)]); res = {}
    for v in ARMS:
        R, cl = [], 0
        for sd in SEEDS: r, cl_ = rec_at(W, *arrays(c, pids, v, sd)); R.append(r); cl = cl + cl_ / len(SEEDS)
        res[v] = (np.mean(R, 0), cl)
    for v in ARMS:
        m, cl = res[v]
        for j, tg in enumerate(TARGETS):
            d = m[:, j] - res["A0"][0][:, j]
            rows.append(dict(mode=mode, persons=len(pids), arm=v, fa_target=tg, recall=m[0, j], lo=np.percentile(m[1:, j], 2.5), hi=np.percentile(m[1:, j], 97.5), diff_vs_A0=d[0], diff_lo=np.percentile(d[1:], 2.5), diff_hi=np.percentile(d[1:], 97.5), share_draws_target_out_of_range=cl[j]))
    if mode == "all":
        for v in ARMS:
            for t in sorted(set(c.type) - {"__fa__"}):
                vals = []
                for sd in SEEDS:
                    ev, de, fa, dy = arrays(c[c.type.isin([t, "__fa__"])], pids, v, sd); f = fa.sum(1) / np.maximum(dy.sum(1), 1e-9); o = np.argsort(f, kind="stable"); vals.append(float(np.interp(0.2, f[o], (de.sum(1) / np.maximum(ev.sum(1), 1e-9))[o])))
                trows.append(dict(arm=v, type=t, n_events=int(arrays(c[c.type.isin([t, "__fa__"])], pids, v, SEEDS[0])[0][0].sum()), recall_at_fa_0_2=np.mean(vals)))
R = pd.DataFrame(rows); R.to_csv("results/e33_gain.csv", index=False); T = pd.DataFrame(trows); T.to_csv("results/e33_per_type.csv", index=False)
d = R[(R["mode"] == "all") & (R.arm == "A1") & (R.fa_target == 0.2)].iloc[0]; adopt = bool(d.diff_lo > 0)
json.dump(dict(rule="adopt insulin in stage 2 only if the 95% CI of the A1-A0 recall gain at 0.2 FA/day is entirely above zero", gain=float(d.diff_vs_A0), ci_lo=float(d.diff_lo), ci_hi=float(d.diff_hi), persons=int(d.persons), adopt_insulin_in_stage2=adopt), open("results/e33_decision.json", "w"), indent=1)
pd.set_option("display.width", 250)
for m in ("all", "AID", "open"):
    x = R[R["mode"] == m]
    if len(x): print(f"\n== {m} ({int(x.persons.iloc[0])} persons): recall [CI] and difference vs A0"); x = x.assign(t=[f"{r:.3f} [{l:.3f},{h:.3f}] d={dd:+.3f} [{dl:+.3f},{dh:+.3f}]" for r, l, h, dd, dl, dh in zip(x.recall, x.lo, x.hi, x.diff_vs_A0, x.diff_lo, x.diff_hi)]); print(x.pivot(index="arm", columns="fa_target", values="t").to_string())
print("\nper type at 0.2 FA/day:"); print(T.pivot(index="type", columns="arm", values="recall_at_fa_0_2").round(2).to_string()); print("\nDECISION:", "ADOPT" if adopt else "DO NOT ADOPT", f"(gain {d.diff_vs_A0:+.3f} [{d.diff_lo:+.3f},{d.diff_hi:+.3f}] at 0.2 FA/day)")
A = R[(R["mode"] == "all")]
pd.DataFrame([dict(experiment="E33", variant=f"stage2_filter__{r.arm}", eval_set="fresh decision persons (train groups 4,5; val group 3; inj seed 500), MetaboNet usable insulin", date="2026-12-21", recall_at_fa_0_2=r.recall, recall_at_fa_0_1=A[(A.arm == r.arm) & (A.fa_target == 0.1)].recall.iloc[0]) for r in A[A.fa_target == 0.2].itertuples()]).to_csv("results/variant_log_all.csv", mode="a", header=False, index=False)
