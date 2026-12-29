"""Step 4d: episode-level uncertainty and the escalation test (needs scripts/run_stage1.py to have run).
For each uncertainty option and escalation rate x in {10, 20, 30}%:
  * the escalation threshold is calibrated on VALIDATION readings (per sampling rate) so that x% of val readings escalate;
  * an event is 'covered' if at least one escalated reading lies in its detection window (first 60 min);
  * cascade-oracle recall = stage 1 catches it OR it is covered (an UPPER BOUND: it assumes a perfect stage 2).
Controls: random escalation at the same rate, and escalating the top-x% by anomaly SCORE (= a lower alert threshold).
Episode-level uncertainty: AUROC of max-uncertainty to separate (a) false from true alert episodes, (b) missed from
caught events. CIs: patient-level bootstrap over the same 97 test series and 10 seeds."""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR, bootstrap as Bo, stage1_models as M

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
cfg = json.load(open("results/stage1_config.json")); thr = cfg["thresholds"]
val = np.load("data/interim/stage1_val_preds.npz")
METHODS = ["cutoff", "evidential", "ensemble3", "ensemble5"]
RATES = PR.ESCALATION_RATES
rng = np.random.default_rng(0)
N_RANDOM = 20

# validation-calibrated uncertainty thresholds per (method, sampling rate, x)
uthr = {(m, st, x): float(np.quantile(val[f"{m}_u"][val["step"] == st], 1 - x)) for m in METHODS for st in (5, 15) for x in RATES}
sthr = {(st, x): float(np.quantile(val["cutoff_p"][val["step"] == st], 1 - x)) for st in (5, 15) for x in RATES}   # score control

def unpack(d, key, n_series, lens):
    """Rebuild full-length arrays (NaN on rows that are not scored) from the concatenated valid-row arrays."""
    out = [np.full(l, np.nan, np.float32) for l in lens]
    ser, row, v = d["series"], d["row"], d[key]
    for i in range(n_series):
        m = ser == i; out[i][row[m]] = v[m]
    return out

ev_rows, per_rows, epi_rows = [], [], []
lens = [len(s) for s in test]
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(test, seed)
    d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz")
    P = {m: unpack(d, f"{m}_p", len(outs), lens) for m in METHODS}; U = {m: unpack(d, f"{m}_u", len(outs), lens) for m in METHODS}
    for si, (s, e) in enumerate(zip(outs, evs)):
        step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy(); valid = ~np.isnan(P["cutoff"][si])
        if len(e) == 0 and True:
            pass
        wins = []
        for ev in e.itertuples():
            st, en = E.detection_window(ev); wins.append(((ts >= st) & (ts <= en) & valid, ev))
        for m in METHODS:
            p, u = P[m][si], U[m][si]
            alarm = (p >= thr[m]) & valid
            # ---- episode-level uncertainty (a): alert episodes, false vs true
            in_win = np.zeros(len(s), bool)
            for _, ev in wins:
                a0, a1 = E.attribution_window(ev); in_win |= (ts >= a0) & (ts <= a1)
            for lo, hi in E.episodes(alarm, ts, step):
                epi_rows.append(dict(kind="alert_episode", method=m, sampling_min=step, inj_seed=seed, pid=str(s.patient_id.iloc[0]),
                                     label_false=int(not in_win[lo:hi + 1].any()), u=float(np.nanmax(u[lo:hi + 1])), p=float(np.nanmax(p[lo:hi + 1]))))
            for w, ev in wins:
                caught = bool((alarm & w).any())
                if w.any():                                                                                       # (b) events
                    epi_rows.append(dict(kind="event", method=m, sampling_min=step, inj_seed=seed, pid=str(s.patient_id.iloc[0]),
                                         label_false=int(not caught), u=float(np.nanmax(u[w])), p=float(np.nanmax(p[w])), type=ev.type))
                row = dict(method=m, sampling_min=step, inj_seed=seed, pid=str(s.patient_id.iloc[0]), type=ev.type,
                           caught=caught, n_valid_in_window=int(w.sum()))
                for x in RATES:
                    row[f"cov_u_{int(x*100)}"] = bool((w & (u >= uthr[(m, step, x)])).any())
                    if m == "cutoff":
                        row[f"cov_score_{int(x*100)}"] = bool((w & (p >= sthr[(step, x)])).any())
                        row[f"cov_rand_{int(x*100)}"] = float(1 - (1 - x) ** w.sum())                              # expected, random escalation
                ev_rows.append(row)
            for x in RATES:                                                                                      # realised rate
                per_rows.append(dict(method=m, sampling_min=step, inj_seed=seed, x=x, n_valid=int(valid.sum()),
                                     n_esc=int(((u >= uthr[(m, step, x)]) & valid).sum()),
                                     n_esc_normal=int(((u >= uthr[(m, step, x)]) & valid & (s.event_id.to_numpy() < 0)).sum())))
    print("seed", seed, "done", flush=True)

EV = pd.DataFrame(ev_rows); EV.to_csv("results/escalation_events.csv", index=False)
EP = pd.DataFrame(epi_rows)
# ---- episode-level uncertainty AUROCs (pooled over seeds)
au = []
for (kind, m, st), g in EP.groupby(["kind", "method", "sampling_min"]):
    au.append(dict(kind=kind, method=m, sampling_min=st, n=len(g), share_positive=g.label_false.mean(),
                   auroc_unc=M.auroc(g.u.to_numpy(), g.label_false.to_numpy()), auroc_score_p=M.auroc(g.p.to_numpy(), g.label_false.to_numpy())))
pd.DataFrame(au).to_csv("results/escalation_episode_auroc.csv", index=False)
RT = pd.DataFrame(per_rows).groupby(["method", "sampling_min", "x"]).agg(n_valid=("n_valid", "sum"), n_esc=("n_esc", "sum"), n_esc_normal=("n_esc_normal", "sum")).reset_index()
RT["realised_rate"] = RT.n_esc / RT.n_valid; RT["share_of_escalations_on_normal"] = RT.n_esc_normal / RT.n_esc
RT.to_csv("results/escalation_rates.csv", index=False)

# ---- coverage of missed events, by group, with patient-level bootstrap
GROUPS = {"all": None, "bias+delay+stealthy": ["bias", "delay", "stealthy_meal"], "dropout": ["dropout"], "pisa": ["pisa"], "drift": ["drift"]}
recs = []
for gname, types in GROUPS.items():
    g = EV if types is None else EV[EV.type.isin(types)]
    for x in RATES:
        k = int(x * 100)
        for kind, col in (("uncertainty", f"cov_u_{k}"), ("score_control", f"cov_score_{k}"), ("random_control", f"cov_rand_{k}")):
            gg = g[g.method == "cutoff"] if kind != "uncertainty" else g
            gg = gg.assign(cov=gg[col].astype(float), missed=(~gg.caught).astype(float))
            gg["n_events"] = 1; gg["n_caught"] = gg.caught.astype(float); gg["n_missed"] = gg.missed
            gg["n_missed_cov"] = gg.missed * gg["cov"]; gg["n_cascade"] = gg.n_caught + gg.n_missed_cov
            recs.append(gg.assign(group=gname, esc_rate=x, source=kind)[["method", "sampling_min", "pid", "inj_seed", "group", "esc_rate", "source",
                                                                           "n_events", "n_caught", "n_missed", "n_missed_cov", "n_cascade"]])
R = pd.concat(recs)
R.to_csv("results/escalation_per_series.csv", index=False)
d = lambda n, dd: np.where(dd > 0, n / np.where(dd > 0, dd, 1), np.nan)
MET = {"stage1_recall": lambda t: d(t.n_caught, t.n_events), "missed_covered_share": lambda t: d(t.n_missed_cov, t.n_missed),
       "cascade_oracle_recall": lambda t: d(t.n_cascade, t.n_events)}
CI = Bo.boot_ci(R, ["sampling_min", "method", "group", "esc_rate", "source"], MET); CI.to_csv("results/escalation_ci.csv", index=False)
pd.set_option("display.width", 250)
f = lambda r: f"{r.estimate:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]"
CI["v"] = CI.apply(f, axis=1)
t = CI[(CI.metric == "missed_covered_share") & (CI.group.isin(["bias+delay+stealthy", "all"]))]
print(t.pivot_table(index=["sampling_min", "group", "esc_rate"], columns=["source", "method"], values="v", aggfunc="first").to_string())
print(pd.DataFrame(au).round(3).to_string())
print(RT.round(3).to_string())
