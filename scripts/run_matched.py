"""Matched operating points: recall of each stage-1 variant at the SAME false alarms per patient-day (0.3 and 0.5),
separately for 5-min and 15-min series; per-type recall; patient-level bootstrap CIs, paired across variants.
Variants (all rules + window features + tiny MLP, only the extra inputs differ):
  base = no Kalman (deployed) | kalman = + Kalman features | mlp_fc = + forecast residual from the tiny MLP forecaster |
  lin_fc = + forecast residual from a LINEAR forecaster.
The alert threshold of every variant is set on the TEST scores (pooled over seeds 1-10 and persons of that sampling rate) so that the
pooled false alarms per day equal the target. That compares the variants' recall-vs-false-alarm curves; it is not a deployable
threshold-setting rule (the deployed threshold comes from validation). The threshold is kept fixed inside the bootstrap, so
the achieved false-alarm rate is reported with its own CI."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR

TARGETS = (0.3, 0.5)
VAR = {"base": "abl_no_forecaster_p", "kalman": "abl_with_kalman_p", "mlp_fc": "cutoff_p", "lin_fc": "abl_with_linear_p"}   # mlp_fc = DEPLOYED model
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
lens = [len(s) for s in test]; steps = np.array([int(s.sampling_min.iloc[0]) for s in test])
grace = np.timedelta64(E.GRACE_MIN, "m")

# ---- per (seed, series): timestamps, attribution mask, days, events, valid mask, scores per variant
data = []   # list of dict per seed
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(test, seed)
    d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz"); ser, row = d["series"], d["row"]
    P = {}
    for v, key in VAR.items():
        arr = [np.full(l, np.nan, np.float32) for l in lens]
        for i in range(len(outs)):
            m = ser == i; arr[i][row[m]] = d[key][m]
        P[v] = arr
    items = []
    for i, (s, e) in enumerate(zip(outs, evs)):
        ts = s.timestamp.to_numpy(); inw = np.zeros(len(s), bool)
        for ev in e.itertuples():
            a0, a1 = E.attribution_window(ev); inw |= (ts >= a0) & (ts <= a1)
        items.append(dict(s=s, e=e, ts=ts, inw=inw, step=int(steps[i]), days=int(s.timestamp.dt.normalize().nunique()), pid=str(s.patient_id.iloc[0])))
    data.append((seed, items, P)); print("seed", seed, flush=True)

def fa_pooled(v, step, t):
    fa = days = 0
    for seed, items, P in data:
        for i, it in enumerate(items):
            if it["step"] != step: continue
            p = P[v][i]; al = (p >= t) & ~np.isnan(p)
            eps = E.episodes(E.full_alarm(al, it["s"]), it["ts"], step)
            fa += len(eps) - sum(it["inw"][lo:hi + 1].any() for lo, hi in eps); days += it["days"]
    return fa / days

def find_threshold(v, step, target):
    allp = np.concatenate([P[v][i][~np.isnan(P[v][i])] for _, items, P in data for i, it in enumerate(items) if it["step"] == step])
    grid = np.unique(np.quantile(allp, np.linspace(0.85, 0.99995, 30)))
    fas = [fa_pooled(v, step, t) for t in grid]
    j = next((k for k, f in enumerate(fas) if f <= target), len(grid) - 1)       # first (lowest) grid threshold within target
    if j == 0: return float(grid[0]), fas[0]
    lo, hi = grid[j - 1], grid[j]                                                  # FA(lo) > target >= FA(hi): bisect
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if fa_pooled(v, step, mid) <= target: hi = mid
        else: lo = mid
    return float(hi), fa_pooled(v, step, hi)

TYPES = sorted(set(t for _, items, _ in data for it in items if len(it["e"]) for t in it["e"].type))
thr_rows, cnt_rows = [], []
for step in (5, 15):
    for v in VAR:
        for target in TARGETS:
            t, fa = find_threshold(v, step, target); thr_rows.append(dict(variant=v, sampling_min=step, target_fa=target, threshold=t, pooled_fa=fa)); print(step, v, target, round(t, 4), round(fa, 3), flush=True)
            for seed, items, P in data:
                for i, it in enumerate(items):
                    if it["step"] != step: continue
                    p = P[v][i]; al = (p >= t) & ~np.isnan(p)
                    r = E.evaluate_series(it["s"], it["e"], al)
                    ev = r["events"]; base = dict(variant=v, sampling_min=step, target_fa=target, pid=it["pid"], inj_seed=seed)
                    cnt_rows.append(dict(base, type="__fa__", n_events=0, n_det=0, n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"]))
                    for typ, g in (ev.groupby("type") if len(ev) else []):
                        cnt_rows.append(dict(base, type=typ, n_events=len(g), n_det=int(g.detected.sum()), n_eps=0, true_eps=0, days=0))
pd.DataFrame(thr_rows).to_csv("results/matched_fa_thresholds.csv", index=False)
C = pd.DataFrame(cnt_rows); C.to_csv("results/matched_fa_counts.csv", index=False)

# ---- bootstrap by patient, paired across variants
rng = np.random.default_rng(PR.BOOT_SEED); est, diffs = [], []
PAIRS = [("mlp_fc", "base"), ("lin_fc", "base"), ("mlp_fc", "lin_fc"), ("kalman", "base"), ("mlp_fc", "kalman"), ("lin_fc", "kalman")]
GROUPS = {t: [t] for t in TYPES}; GROUPS["ALL"] = TYPES; GROUPS["ALL_ex_drift"] = [t for t in TYPES if t != "drift"]; GROUPS["ALL_ex_dropout"] = [t for t in TYPES if t != "dropout"]
GROUPS["bias+delay+stealthy"] = ["bias", "delay", "stealthy_meal"]
for (step, target), g in C.groupby(["sampling_min", "target_fa"]):
    pids = np.array(sorted(g.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
    M = {}
    for v, gv in g.groupby("variant"):
        piv = gv.groupby(["pid", "type"])[["n_events", "n_det", "n_eps", "true_eps", "days"]].sum()
        mat = {k: piv[k].unstack("type").reindex(pids).fillna(0.0) for k in ("n_events", "n_det")}
        fa = piv.xs("__fa__", level="type").reindex(pids).fillna(0.0)
        res = {}
        for gn, ts_ in GROUPS.items():
            cols = [t for t in ts_ if t in mat["n_events"].columns]
            n = mat["n_events"][cols].sum(1).to_numpy(); dd = mat["n_det"][cols].sum(1).to_numpy()
            res[gn] = (W @ dd) / np.maximum(W @ n, 1), dd.sum() / max(n.sum(), 1), n.sum() > 0
        e = fa.n_eps.to_numpy() - fa.true_eps.to_numpy(); days = fa.days.to_numpy()
        res["__fa__"] = ((W @ e) / np.maximum(W @ days, 1), e.sum() / max(days.sum(), 1), True)
        M[v] = res
    for v, res in M.items():
        for gn, (bs, pt, ok) in res.items():
            if ok: est.append(dict(sampling_min=step, target_fa=target, variant=v, group=gn, estimate=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5),
                                   n_events=int(g[(g.variant == v) & g.type.isin(GROUPS.get(gn, []))].n_events.sum()) // 1 if gn != "__fa__" else np.nan))
    for x, y in PAIRS:
        for gn in list(GROUPS) + ["__fa__"]:
            if M[x][gn][2]:
                d = M[x][gn][0] - M[y][gn][0]; diffs.append(dict(sampling_min=step, target_fa=target, a=x, b=y, group=gn, diff=M[x][gn][1] - M[y][gn][1],
                                                                 ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5), excludes_zero=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)))
pd.DataFrame(est).to_csv("results/matched_fa_recall.csv", index=False); D = pd.DataFrame(diffs); D.to_csv("results/matched_fa_diff.csv", index=False)
pd.set_option("display.width", 250); f = lambda r: f"{r.estimate:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]"
Eg = pd.DataFrame(est); Eg["v"] = Eg.apply(f, axis=1)
print(Eg[Eg.group.isin(["ALL", "ALL_ex_drift", "__fa__"])].pivot_table(index=["sampling_min", "target_fa", "group"], columns="variant", values="v", aggfunc="first").to_string())
D["v"] = D.apply(lambda r: f"{r['diff']:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]{'*' if r.excludes_zero else ''}", axis=1)
for step in (15, 5):
    for target in TARGETS:
        t = D[(D.sampling_min == step) & (D.target_fa == target) & D.a.isin(["mlp_fc", "lin_fc"]) & D.b.isin(["base", "lin_fc"]) & ~((D.a == "lin_fc") & (D.b == "lin_fc"))]
        print(f"\n{step} min, FA target {target}: difference in recall (* = CI excludes 0)")
        print(t.pivot_table(index="group", columns=["a", "b"], values="v", aggfunc="first").to_string())
