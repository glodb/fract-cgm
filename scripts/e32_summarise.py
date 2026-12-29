"""E32 summary (validation persons only): recall at 0.1 / 0.2 / 0.5 false alarms per patient-day per variant, mean over 3 training seeds, 95% patient-bootstrap CIs (1000 draws, the SAME person weights for every variant and seed),
paired differences to the baseline B, for: DEV1, DEV3, both together, each as all persons / AID sources / open-loop sources; per-type recall at 0.2 FA/day. A target outside the swept false-alarm range is clamped (share of such draws reported).
Outputs results/e32_gain.csv, results/e32_per_type.csv; appends the variants to results/variant_log_all.csv."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
AID = {"DCLP3", "DCLP5", "Flair", "IOBP2", "Loop", "PEDAP", "AZT1D", "CTR3"}; TARGETS = (0.1, 0.2, 0.5); NB = 1000
C = pd.read_csv("results/e32_dev1_counts.csv.gz"); C["src"] = C.pid.str.split("_").str[0]; C["mode"] = np.where(C.src.isin(AID), "AID", "open"); rng = np.random.default_rng(32)
VARS = ["B", "I", "IC", "If", "Ic"]; SEEDS = sorted(C.seed.unique()); G = int(C.g.max()) + 1
def arrays(c, pids, variant, seed):
    x = c[(c.variant == variant) & (c.seed == seed)]; ix = {p: i for i, p in enumerate(pids)}; ev = np.zeros((G, len(pids))); de = np.zeros((G, len(pids))); fa = np.zeros((G, len(pids))); dy = np.zeros((G, len(pids)))
    for g, gg in x.groupby("g"):
        e = gg[gg.type != "__fa__"]; f = gg[gg.type == "__fa__"]; r = f.pid.map(ix).to_numpy(); fa[g, r] = f.fa.to_numpy(); dy[g, r] = f.days.to_numpy()
        rr = e.groupby("pid")[["n_events", "n_det"]].sum(); k = rr.index.map(ix).to_numpy(); ev[g, k] = rr.n_events.to_numpy(); de[g, k] = rr.n_det.to_numpy()
    return ev, de, fa, dy
def rec_at(W, ev, de, fa, dy):
    rec = (W @ de.T) / np.maximum(W @ ev.T, 1e-9); f = (W @ fa.T) / np.maximum(W @ dy.T, 1e-9); out = np.zeros((len(W), len(TARGETS))); clamp = np.zeros(len(TARGETS))
    for i in range(len(W)):
        o = np.argsort(f[i], kind="stable"); out[i] = np.interp(TARGETS, f[i][o], rec[i][o]); clamp += (np.array(TARGETS) < f[i].min()) | (np.array(TARGETS) > f[i].max())
    return out, clamp / len(W)
rows, trows = [], []
for setname, sets in (("DEV1", ["dev1"]), ("DEV3", ["dev3"]), ("DEV1+DEV3", ["dev1", "dev3"])):
    for mode in ("all", "AID", "open"):
        c = C[C.evset.isin(sets)]; c = c if mode == "all" else c[c["mode"] == mode]; pids = sorted(c.pid.unique())
        if len(pids) < 3: continue
        W = np.vstack([np.ones(len(pids)), rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=NB)]); res = {}
        for v in VARS:
            R, cl = [], 0
            for sd in SEEDS:
                ev, de, fa, dy = arrays(c, pids, v, sd); r, cl_ = rec_at(W, ev, de, fa, dy); R.append(r); cl = cl + cl_ / len(SEEDS)
            res[v] = (np.mean(R, 0), cl)
        for v in VARS:
            m, cl = res[v]
            for j, tg in enumerate(TARGETS):
                d = m[:, j] - res["B"][0][:, j]
                rows.append(dict(eval_set=setname, mode=mode, persons=len(pids), variant=v, fa_target=tg, recall=m[0, j], lo=np.percentile(m[1:, j], 2.5), hi=np.percentile(m[1:, j], 97.5),
                                 diff_vs_B=d[0], diff_lo=np.percentile(d[1:], 2.5), diff_hi=np.percentile(d[1:], 97.5), share_draws_target_out_of_range=cl[j]))
        if mode == "all" and setname != "DEV3":
            for v in VARS:
                for t, gg in c.groupby("type"):
                    if t == "__fa__": continue
                    cc = c[c.type.isin([t, "__fa__"])]; vals = []
                    for sd in SEEDS:
                        ev, de, fa, dy = arrays(c, pids, v, sd); ev_t, de_t, _, _ = arrays(cc, pids, v, sd); f = fa.sum(1) / np.maximum(dy.sum(1), 1e-9); o = np.argsort(f, kind="stable"); vals.append(float(np.interp(0.2, f[o], (de_t.sum(1) / np.maximum(ev_t.sum(1), 1e-9))[o])))
                    trows.append(dict(eval_set=setname, variant=v, type=t, n_events=int(arrays(cc, pids, v, SEEDS[0])[0][0].sum()), recall_at_fa_0_2=np.mean(vals)))
R = pd.DataFrame(rows); R.to_csv("results/e32_gain.csv", index=False); T = pd.DataFrame(trows); T.to_csv("results/e32_per_type.csv", index=False)
pd.set_option("display.width", 250)
for s in ("DEV1", "DEV3", "DEV1+DEV3"):
    for m in ("all", "AID", "open"):
        x = R[(R.eval_set == s) & (R["mode"] == m)]
        if len(x): print(f"\n== {s} / {m} ({int(x.persons.iloc[0])} persons): recall [CI] and difference vs B"); x = x.assign(txt=[f"{r:.3f} [{l:.3f},{h:.3f}] d={d:+.3f} [{dl:+.3f},{dh:+.3f}]" for r, l, h, d, dl, dh in zip(x.recall, x.lo, x.hi, x.diff_vs_B, x.diff_lo, x.diff_hi)]); print(x.pivot(index="variant", columns="fa_target", values="txt").loc[VARS].to_string())
print("\nper type at 0.2 FA/day (DEV1+DEV3):"); print(T[T.eval_set == "DEV1+DEV3"].pivot(index="type", columns="variant", values="recall_at_fa_0_2")[VARS].round(2).to_string())
V = R[(R.eval_set == "DEV1") & (R["mode"] == "all")]
pd.DataFrame([dict(experiment="E32", variant=f"stage1__{r.variant}", eval_set="DEV1 (val-role group 1, inj seed 300), MetaboNet persons with usable insulin", date="2026-12-21", recall_at_fa_0_2=r.recall, recall_at_fa_0_1=V[(V.variant == r.variant) & (V.fa_target == 0.1)].recall.iloc[0]) for r in V[V.fa_target == 0.2].itertuples()]).to_csv("results/variant_log_all.csv", mode="a", header=False, index=False)
