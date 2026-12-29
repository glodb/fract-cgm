"""Combining stage 1 (rules + window + forecast residual -> tiny MLP) with the Kalman + chi-square detector.
Variants (all parameters tuned on VALIDATION persons, injection seed 200, to false alarms <= 0.3 and 0.5 per patient-day, then applied unchanged to the test persons, seeds 1-10):
  stage1   : alarm if MLP score >= t1                                              (alone)
  kalman   : alarm if Kalman chi-square score >= tk                                (alone, baseline)
  or       : alarm if MLP >= t1 OR Kalman >= tk
  band     : MLP >= t_hi -> alarm; MLP < t_lo -> no alarm; in between Kalman decides (Kalman >= tk). t_lo = r * t_hi
  gate     : Kalman first: Kalman >= k_hi -> alarm; Kalman < k_lo -> normal; in between the MLP decides (MLP >= t1)
For each variant and target the free parameters are searched on a small grid; for every grid point the MLP threshold is solved by
bisection so validation false alarms = target; the grid point with the highest validation event recall is kept.
Needs the scratch rerun of scripts/run_stage1.py (STAGE1_RERUN_DIR) that also stores validation scores with series/row index.
Usage: python scripts/run_combo.py RERUN_DIR"""
import sys, os, json
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR, baselines as B
import run_baselines_matched as RB          # kal_score, fit_models (import has no side effects without cv argument)

RD = sys.argv[1]; TARGETS = (0.3, 0.5)
a = pd.read_parquet("data/splits/assignments.parquet")
train = ES.load_series(ES.pick_persons(a, PR.SPLIT, "train", PR.TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), a, PR.SPLIT, "train", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a, PR.SPLIT, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, PR.SPLIT, "val", PR.MAX_DAYS)
test = ES.load_series(ES.pick_persons(a, PR.SPLIT, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, PR.SPLIT, "test", PR.MAX_DAYS)
kf, _ = RB.fit_models(train)

def make_items(outs, evs, pfile, pkey, vfile=None):
    d = np.load(pfile); ser, row = d["series"], d["row"]; items = []
    for i, (s, e) in enumerate(zip(outs, evs)):
        step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy(); inw = np.zeros(len(s), bool)
        for ev in e.itertuples():
            a0, a1 = E.attribution_window(ev); inw |= (ts >= a0) & (ts <= a1)
        p = np.full(len(s), np.nan, np.float32); m = ser == i; p[row[m]] = d[pkey][m]
        items.append(dict(s=s, e=e, ts=ts, inw=inw, step=step, days=int(s.timestamp.dt.normalize().nunique()), pid=str(s.patient_id.iloc[0]), p=p))
    for step in (5, 15):
        idx = [i for i, it in enumerate(items) if it["step"] == step]
        if not idx: continue
        Z, _ = B.innovations([outs[i] for i in idx], kf[step])
        for j, i in enumerate(idx): items[i]["k"] = RB.kal_score(Z[j], step)
    return items

vo, ve = ES.inject_all(val, PR.NN_VAL_INJ_SEED)
VAL = make_items(vo, ve, f"{RD}/stage1_val_series_preds.npz", "cutoff_p")
TEST = {}
for seed in PR.EVAL_SEEDS:
    o, ev = ES.inject_all(test, seed); TEST[seed] = make_items(o, ev, f"{RD}/stage1_test_preds_seed{seed}.npz", "cutoff_p")
print("loaded val series", len(VAL), "test series", len(TEST[1]), flush=True)

def alarm(var, prm, it):
    p, k = it["p"], it["k"]; ok = ~np.isnan(p); pp = np.nan_to_num(p, nan=-1.0); kk = np.nan_to_num(k, nan=-1.0)
    if var == "stage1": r = pp >= prm["t1"]
    elif var == "kalman": r = kk >= prm["tk"]
    elif var == "or": r = (pp >= prm["t1"]) | (kk >= prm["tk"])
    elif var == "band": r = (pp >= prm["t1"]) | ((pp >= prm["lo"] * prm["t1"]) & (kk >= prm["tk"]))
    elif var == "gate": r = (kk >= prm["khi"]) | ((kk >= prm["klo"]) & (pp >= prm["t1"]))
    return r & ok if var != "kalman" else (kk >= prm["tk"]) & ~np.isnan(k)

def fa_rate(var, prm, items):
    fa = days = 0
    for it in items:
        eps = E.episodes(E.full_alarm(alarm(var, prm, it), it["s"]), it["ts"], it["step"]); fa += len(eps) - sum(it["inw"][lo:hi + 1].any() for lo, hi in eps); days += it["days"]
    return fa / days

def recall(var, prm, items):
    n = d = 0
    for it in items:
        ev = E.evaluate_series(it["s"], it["e"], alarm(var, prm, it))["events"]; n += len(ev); d += int(ev.detected.sum()) if len(ev) else 0
    return d / max(n, 1)

pall = np.concatenate([it["p"][~np.isnan(it["p"])] for it in VAL])
P_GRID = np.unique(np.quantile(pall, np.linspace(0.85, 0.99995, 30)))      # same lower limit (85th percentile) as the matched-FA search elsewhere: a lower threshold merges everything into one alarm episode
def first_ok(fn, grid, target):
    """grid ascending (stricter); first value with FA <= target, refined by bisection with the previous grid point. None if none."""
    fas = [fn(t) for t in grid]; j = next((q for q, f in enumerate(fas) if f <= target), None)
    if j is None: return None
    if j == 0: return float(grid[0])
    lo, hi = grid[j - 1], grid[j]
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fn(mid) <= target: hi = mid
        else: lo = mid
    return float(hi)

def solve_t1(var, prm, target): return first_ok(lambda t: fa_rate(var, dict(prm, t1=t), VAL), np.append(P_GRID, 1.01), target)

kall = np.concatenate([it["k"][~np.isnan(it["k"])] for it in VAL]); KQ = lambda q: float(np.quantile(kall, q))
GRID = {"or": [dict(tk=KQ(q)) for q in (0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.99995)],
        "band": [dict(tk=KQ(q), lo=r) for q in (0.9, 0.97, 0.99, 0.995, 0.999) for r in (0.5, 0.7, 0.85)],
        "gate": [dict(khi=KQ(qh), klo=KQ(ql)) for qh in (0.999, 0.9995, 0.9999) for ql in (0.3, 0.6, 0.8)]}

chosen = []
for target in TARGETS:
    prm = dict(); t1 = solve_t1("stage1", {}, target); chosen.append(dict(variant="stage1", target=target, prm=dict(t1=t1)))
    KG = np.unique(np.quantile(kall, np.linspace(0.85, 0.99995, 30))); hi = first_ok(lambda t: fa_rate("kalman", dict(tk=t), VAL), np.append(KG, 1e4), target)
    chosen.append(dict(variant="kalman", target=target, prm=dict(tk=hi)))
    for var, grid in GRID.items():
        best = None
        for g in grid:
            t1 = solve_t1(var, g, target)
            if t1 is None: continue
            p_ = dict(g, t1=t1); r = recall(var, p_, VAL)
            if best is None or r > best[0]: best = (r, p_)
        print(var, target, "best val recall", None if best is None else round(best[0], 3), best and {k: round(v, 3) for k, v in best[1].items()}, flush=True)
        chosen.append(dict(variant=var, target=target, prm=best[1], val_recall=best[0]))
pd.DataFrame([dict(variant=c["variant"], target_fa=c["target"], val_recall=c.get("val_recall", np.nan), **c["prm"]) for c in chosen]).to_csv("results/combo_params.csv", index=False)

# ---- test counts (per person, seed, type) and shares of windows touched by each stage
cnt, share = [], []
for c in chosen:
    for seed, items in TEST.items():
        for it in items:
            al = alarm(c["variant"], c["prm"], it); r = E.evaluate_series(it["s"], it["e"], al); ev = r["events"]
            base = dict(variant=c["variant"], target_fa=c["target"], group=str(it["step"]), pid=it["pid"], inj_seed=seed)
            cnt.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
            for typ, g in (ev.groupby("type") if len(ev) else []): cnt.append(dict(base, type=typ, n_events=len(g), n_det=int(g.detected.sum()), n_eps=0, true_eps=0, days=0))
            if seed == 1 and c["variant"] in ("band", "gate"):
                p, k = np.nan_to_num(it["p"], nan=-1), np.nan_to_num(it["k"], nan=-1); v = ~np.isnan(it["p"])
                if c["variant"] == "band": used = (p >= c["prm"]["lo"] * c["prm"]["t1"]) & (p < c["prm"]["t1"])         # Kalman consulted
                else: used = (k >= c["prm"]["klo"]) & (k < c["prm"]["khi"])                                           # MLP consulted
                share.append(dict(variant=c["variant"], target_fa=c["target"], group=str(it["step"]), n=int(v.sum()), n_used=int((used & v).sum())))
C = pd.DataFrame(cnt); C.to_csv("results/combo_counts.csv", index=False)
sh = pd.DataFrame(share).groupby(["variant", "target_fa", "group"])[["n", "n_used"]].sum().reset_index(); sh["share_second_stage"] = sh.n_used / sh.n; sh.to_csv("results/combo_share.csv", index=False)

TYPES = sorted(t for t in C.type.unique() if t != "__fa__")
GR = {t: [t] for t in TYPES}; GR["ALL"] = TYPES; GR["ALL_ex_drift"] = [t for t in TYPES if t != "drift"]; GR["ALL_ex_dropout"] = [t for t in TYPES if t != "dropout"]; GR["bias+delay+stealthy"] = ["bias", "delay", "stealthy_meal"]
rng = np.random.default_rng(PR.BOOT_SEED); est, diffs = [], []
for (g_, target), cg in list(C.groupby(["group", "target_fa"])) + [("all", t) for t in []]:
    pass
C2 = pd.concat([C, C.assign(group="all")])
for (g_, target), cg in C2.groupby(["group", "target_fa"]):
    pids = np.array(sorted(cg.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); M = {}
    for v, gv in cg.groupby("variant"):
        piv = gv.groupby(["pid", "type"])[["n_events", "n_det", "n_eps", "true_eps", "days"]].sum()
        mat = {q: piv[q].unstack("type").reindex(pids).fillna(0.0) for q in ("n_events", "n_det")}; fa = piv.xs("__fa__", level="type").reindex(pids).fillna(0.0); res = {}
        for gn, ts_ in GR.items():
            cols = [t for t in ts_ if t in mat["n_events"].columns]; n = mat["n_events"][cols].sum(1).to_numpy(); dd = mat["n_det"][cols].sum(1).to_numpy()
            res[gn] = ((W @ dd) / np.maximum(W @ n, 1), dd.sum() / max(n.sum(), 1), n.sum() > 0, int(n.sum()))
        e = fa.n_eps.to_numpy() - fa.true_eps.to_numpy(); days = fa.days.to_numpy()
        res["__fa__"] = ((W @ e) / np.maximum(W @ days, 1), e.sum() / max(days.sum(), 1), True, int(days.sum())); M[v] = res
    for v, res in M.items():
        for gn, (bs, pt, ok, n) in res.items():
            if ok: est.append(dict(group=g_, target_fa=target, variant=v, type_group=gn, estimate=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5), n=n, n_persons=len(pids)))
    for x in ("kalman", "or", "band", "gate"):
        for gn in list(GR) + ["__fa__"]:
            if M[x][gn][2] and M["stage1"][gn][2]:
                d = M[x][gn][0] - M["stage1"][gn][0]; lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
                diffs.append(dict(group=g_, target_fa=target, a=x, b="stage1", type_group=gn, diff=M[x][gn][1] - M["stage1"][gn][1], ci_low=lo, ci_high=hi, excludes_zero=bool(lo > 0 or hi < 0), n=M[x][gn][3], n_persons=len(pids)))
pd.DataFrame(est).to_csv("results/combo_recall.csv", index=False); D = pd.DataFrame(diffs); D.to_csv("results/combo_diff.csv", index=False)
pd.set_option("display.width", 250); Eg = pd.DataFrame(est); Eg["v"] = Eg.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}]", axis=1)
print(Eg[Eg.type_group.isin(["ALL", "__fa__", "pisa", "bias", "stealthy_meal"])].pivot_table(index=["group", "target_fa", "type_group"], columns="variant", values="v", aggfunc="first").to_string())
D["v"] = D.apply(lambda r: f"{r['diff']:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]{'*' if r.excludes_zero else ''}", axis=1)
print(D[D.type_group.isin(["ALL", "__fa__"])].pivot_table(index=["group", "target_fa", "type_group"], columns="a", values="v", aggfunc="first").to_string())
print(sh.to_string())
