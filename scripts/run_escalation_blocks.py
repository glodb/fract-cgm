"""Step 4e: window-level escalation test (the fair version). The unit that the phone would be asked to classify is a
60-minute block (clock-aligned hour). Block score = max over its scored readings of the uncertainty (or of the anomaly score
for the control). The top-x% blocks are escalated, with the cut-off calibrated on VALIDATION blocks per sampling rate.
An event is 'covered' if any block overlapping its detection window (first 60 min) is escalated. Random escalation
covers 1-(1-x)^k of events by construction (k = blocks overlapped), so any gain over it is real.
Also: AUROC of block score for 'block contains the onset of an event that stage 1 MISSED' vs 'block with no event at all'."""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src import evalset as ES, evaluate as E, protocol as PR, bootstrap as Bo, stage1_models as M

a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
test = ES.load_series(ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED), a, SP, "test", PR.MAX_DAYS)
val = ES.load_series(ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), a, SP, "val", PR.MAX_DAYS)
cfg = json.load(open("results/stage1_config.json")); thr = cfg["thresholds"]
METHODS = ["cutoff", "evidential", "ensemble3", "ensemble5"]; RATES = PR.ESCALATION_RATES

def block_scores(ts, score):
    """max score per clock-aligned hour; returns (block key array per row, dict key->score)."""
    key = ts.astype("datetime64[h]").astype("int64")
    ok = ~np.isnan(score)
    df = pd.DataFrame(dict(k=key[ok], s=score[ok])).groupby("k").s.max()
    return key, df

# ---- validation block scores -> per (method, step, x) cut-offs
vd = np.load("data/interim/stage1_val_preds.npz")
vouts, _ = ES.inject_all(val, PR.NN_VAL_INJ_SEED)
off = 0; vals = {m: {5: [], 15: []} for m in METHODS + ["score"]}
for s in vouts:
    valid = ~np.isnan(s.glucose_obs.to_numpy(float)); n = int(valid.sum()); step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy()
    for m in METHODS + ["score"]:
        arr = np.full(len(s), np.nan); arr[valid] = vd[("cutoff_p" if m == "score" else f"{m}_u")][off:off + n]
        vals[m][step].append(block_scores(ts, arr)[1].to_numpy())
    off += n
assert off == len(vd["y"]), "val rows do not line up"
cut = {(m, st, x): float(np.quantile(np.concatenate(vals[m][st]), 1 - x)) for m in vals for st in (5, 15) for x in RATES}

rows, blk_rows = [], []
lens = [len(s) for s in test]
for seed in PR.EVAL_SEEDS:
    outs, evs = ES.inject_all(test, seed)
    d = np.load(f"data/interim/stage1_test_preds_seed{seed}.npz")
    def unpack(key):
        out = [np.full(l, np.nan, np.float32) for l in lens]; ser, row, v = d["series"], d["row"], d[key]
        for i in range(len(outs)):
            m = ser == i; out[i][row[m]] = v[m]
        return out
    P = {m: unpack(f"{m}_p") for m in METHODS}; U = {m: unpack(f"{m}_u") for m in METHODS}
    for si, (s, e) in enumerate(zip(outs, evs)):
        step = int(s.sampling_min.iloc[0]); ts = s.timestamp.to_numpy(); pid = str(s.patient_id.iloc[0])
        key = ts.astype("datetime64[h]").astype("int64")
        for m in METHODS:
            p, u = P[m][si], U[m][si]; valid = ~np.isnan(p); alarm = (p >= thr[m]) & valid
            bs = {"u": block_scores(ts, u)[1], "p": block_scores(ts, P["cutoff"][si])[1]}
            esc = {(x): set(bs["u"].index[bs["u"] >= cut[(m, step, x)]]) for x in RATES}
            esc_s = {(x): set(bs["p"].index[bs["p"] >= cut[("score", step, x)]]) for x in RATES}
            ev_blocks = set(); missed_blocks = set()
            for ev in e.itertuples():
                st, en = E.detection_window(ev); w = (ts >= st) & (ts <= en)
                blocks = [b for b in np.unique(key[w]) if b in bs["u"].index]
                caught = bool((alarm & w).any())
                ev_blocks |= set(np.unique(key[(ts >= np.datetime64(ev.start)) & (ts <= np.datetime64(ev.end) + np.timedelta64(30, "m"))]))
                if not caught: missed_blocks |= set(blocks)
                if not blocks: continue
                r = dict(method=m, sampling_min=step, inj_seed=seed, pid=pid, type=ev.type, caught=caught, k_blocks=len(blocks))
                for x in RATES:
                    k = int(x * 100)
                    r[f"cov_u_{k}"] = any(b in esc[x] for b in blocks)
                    r[f"cov_rand_{k}"] = 1 - (1 - x) ** len(blocks)
                    if m == "cutoff": r[f"cov_score_{k}"] = any(b in esc_s[x] for b in blocks)
                rows.append(r)
            # block-level labels for AUROC: positive = block overlapping a missed event's detection window; negative = no event at all
            allb = bs["u"].index.to_numpy()
            for b, uu, pp in zip(allb, bs["u"].to_numpy(), bs["p"].reindex(allb).to_numpy()):
                if b in missed_blocks or b not in ev_blocks:
                    blk_rows.append((m, step, seed, pid, int(b in missed_blocks), float(uu), float(pp)))
    print("seed", seed, "done", flush=True)

EV = pd.DataFrame(rows); EV.to_csv("results/escalation_blocks_events.csv", index=False)
BL = pd.DataFrame(blk_rows, columns=["method", "sampling_min", "inj_seed", "pid", "is_missed_event_block", "u", "p"])
au = [dict(method=m, sampling_min=st, n_blocks=len(g), n_positive=int(g.is_missed_event_block.sum()),
           auroc_uncertainty=M.auroc(g.u.to_numpy(), g.is_missed_event_block.to_numpy()), auroc_anomaly_score=M.auroc(g.p.to_numpy(), g.is_missed_event_block.to_numpy()))
      for (m, st), g in BL.groupby(["method", "sampling_min"])]
pd.DataFrame(au).to_csv("results/escalation_blocks_auroc.csv", index=False)

GROUPS = {"all": None, "bias+delay+stealthy": ["bias", "delay", "stealthy_meal"], "pisa": ["pisa"], "dropout": ["dropout"], "replay": ["replay"]}
recs = []
for gname, types in GROUPS.items():
    g = EV if types is None else EV[EV.type.isin(types)]
    for x in RATES:
        k = int(x * 100)
        for kind, col in (("uncertainty", f"cov_u_{k}"), ("score_control", f"cov_score_{k}"), ("random_control", f"cov_rand_{k}")):
            gg = g if kind == "uncertainty" else g[g.method == "cutoff"]
            gg = gg.assign(n_events=1, n_caught=gg.caught.astype(float), n_missed=(~gg.caught).astype(float))
            gg["n_missed_cov"] = gg.n_missed * gg[col].astype(float); gg["n_cascade"] = gg.n_caught + gg.n_missed_cov
            recs.append(gg.assign(group=gname, esc_rate=x, source=kind)[["method", "sampling_min", "pid", "inj_seed", "group", "esc_rate", "source",
                                                                          "n_events", "n_caught", "n_missed", "n_missed_cov", "n_cascade"]])
R = pd.concat(recs); R.to_csv("results/escalation_blocks_per_series.csv", index=False)
dv = lambda n, dd: np.where(dd > 0, n / np.where(dd > 0, dd, 1), np.nan)
MET = {"stage1_recall": lambda t: dv(t.n_caught, t.n_events), "missed_covered_share": lambda t: dv(t.n_missed_cov, t.n_missed),
       "cascade_oracle_recall": lambda t: dv(t.n_cascade, t.n_events)}
CI = Bo.boot_ci(R, ["sampling_min", "method", "group", "esc_rate", "source"], MET); CI.to_csv("results/escalation_blocks_ci.csv", index=False)
pd.set_option("display.width", 260)
CI["v"] = CI.apply(lambda r: f"{r.estimate:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]", axis=1)
for g in ("bias+delay+stealthy", "all"):
    t = CI[(CI.metric == "missed_covered_share") & (CI.group == g)]
    print("share of MISSED events covered -", g); print(t.pivot_table(index=["sampling_min", "esc_rate"], columns=["source", "method"], values="v", aggfunc="first").to_string())
print(pd.DataFrame(au).round(3).to_string())
