import sys, json, time, os
sys.path.insert(0, ".")
import os; os.environ.setdefault("STAGE1_CLOCK", "on")      # these exploratory scripts index the 29-column layout (clock columns present)
import numpy as np, pandas as pd, torch, xgboost as xgb
from multiprocessing import Pool
from scipy.stats import chi2
from src import evalset as ES, protocol as PR, stage1_features as F, stage1_models as M, forecaster as Fc, evaluate as E, stage2 as S2, baselines as BL
MODE = "t1"; t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
TAG = "noclock"; WIN_MIN = 720; RULES = ["r_frozen", "r_range", "r_rate", "r_pisa"]; CLOCK = ["hour_sin", "hour_cos"]
cfg = json.load(open("results/stage1_config.json")); fn = torch.load("results/forecaster_nets.pt", weights_only=False)["mlp"]; nets = {}
for st in (5, 15):
    n = Fc.Forecaster(Fc.n_hist(st)); n.load_state_dict(fn[st]); nets[st] = n.eval()
kf = {int(k): v for k, v in cfg["kalman"].items()}; lim = {int(k): v for k, v in cfg["rate_limits"].items()}
MC = json.load(open(f"results/timefix/stage1_{TAG}.json")); mu, sd = np.array(MC["mu"]), np.array(MC["sd"]); ALLC = MC["all_cols"]; IDX = [ALLC.index(c) for c in MC["cols"]]
net = M.TinyMLP(len(IDX), 1); net.load_state_dict(torch.load(f"results/timefix/stage1_{TAG}.pt")["0"]); net.eval()
a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
def load(role, n, pick, grp): return ES.load_series(ES.pick_persons_group(a, SP, role, n, pick, grp), a, SP, role, PR.MAX_DAYS)
def kal_score(z, step, window_min=60):
    w = max(1, int(round(window_min / step))); s = pd.Series(np.where(np.isnan(z), 0.0, z ** 2)).rolling(w, min_periods=1).sum().to_numpy()
    n = pd.Series((~np.isnan(z)).astype(float)).rolling(w, min_periods=1).sum().to_numpy().astype(int); out = np.full(len(z), np.nan); ok = n > 0
    out[ok] = -chi2.logsf(s[ok], n[ok]); return np.minimum(out, 1e4)
def rel_feats(s, step):
    g = pd.Series(s.glucose_obs.to_numpy(float)); w = 1440 // step; past = g.shift(1); r = past.rolling(w, min_periods=max(4, w // 4))
    med, q1, q3 = r.median(), r.quantile(0.25), r.quantile(0.75); iqr = (q3 - q1).clip(lower=5.0); k = max(2, 60 // step); m = g.rolling(k, min_periods=1)
    return np.stack([((g - med) / iqr), ((m.mean() - med) / iqr), ((m.min() - med) / iqr), ((m.max() - med) / iqr), med, iqr], 1).astype(np.float32)
def ctx_feats(p, rule, valid, step):
    pm = pd.Series(np.where(valid, p, np.nan)); k = lambda m: max(1, m // step); w = 1440 // step
    c = [pm.rolling(k(30), min_periods=1).max(), pm.rolling(k(60), min_periods=1).max(), pm.rolling(k(60), min_periods=1).mean(), pm.rolling(k(180), min_periods=1).max(),
         pd.Series(rule.astype(float)).rolling(k(60), min_periods=1).sum()]
    past = pm.shift(1).rolling(w, min_periods=max(4, w // 4)); med, q90 = past.median(), past.quantile(0.9)
    return np.stack(c + [med, pm - med, q90], 1).astype(np.float32)
CTX = ["p_max30", "p_max60", "p_mean60", "p_max180", "rule_cnt60", "p_med24", "p_dev24", "p_q90_24"]
COLS29 = F.RULE_COLS + F.WINDOW_COLS + Fc.FC_COLS; REL = ["rel_g", "rel_mean60", "rel_min60", "rel_max60", "med24", "iqr24"]
WN = S2.features(np.zeros((2, S2.n_win(5, WIN_MIN)), np.float32) + 100, 5).shape[1]; COLNAMES = COLS29 + ["p_stage1"] + [f"w{i}" for i in range(WN)] + REL + ["step_norm"] + CTX
def per_series(outs, evs):
    feats = F.build_features(outs, kf, lim); fcs = Fc.features(outs, nets); res = []
    for s, f, c, ev in zip(outs, feats, fcs, evs):
        step = int(s.sampling_min.iloc[0]); fr = pd.concat([f, c], axis=1); X = fr[COLS29].to_numpy(np.float64)
        Xs = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -6, 6).astype(np.float32)[:, IDX]
        with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(Xs)).squeeze(1)).numpy()
        valid = ~np.isnan(s.glucose_obs.to_numpy(float)); ts = s.timestamp.to_numpy(); pos = np.zeros(len(s), bool); drift = np.zeros(len(s), bool)
        for e in ev.itertuples():
            a0, a1 = E.attribution_window(e); m = (ts >= a0) & (ts <= a1)
            if e.type == "drift": drift |= m
            else: pos |= m
        rule = fr[RULES].to_numpy().max(1) > 0
        res.append(dict(step=step, X=X.astype(np.float32), p=p, rule=rule, valid=valid, pos=pos, drift=drift, kal=kal_score(f.k_z.to_numpy(float), step), z=f.k_z.to_numpy(float),
                        rel=rel_feats(s, step), ctx=ctx_feats(p, rule, valid, step)))
    return res
def rows_matrix(outs, R, sel):
    X, ser, row = [], [], []
    for i, (s, r) in enumerate(zip(outs, R)):
        idx = sel[i]
        if len(idx) == 0: continue
        st = r["step"]; W, _, _ = S2.series_windows(s, st, WIN_MIN); wf = S2.features(W[idx], st)
        X.append(np.concatenate([r["X"][idx], r["p"][idx, None], wf, r["rel"][idx], np.full((len(idx), 1), st / 15.0, np.float32), r["ctx"][idx]], 1)); ser.append(np.full(len(idx), i)); row.append(idx)
    return np.concatenate(X), np.concatenate(ser), np.concatenate(row)
def make_set(role, per_src, pick, grp, seeds):
    ser = load(role, per_src, pick, grp); out = []
    for sd_ in seeds:
        o, e = ES.inject_all(ser, sd_); out.append((o, e, per_series(o, e)))
    log(role, "group", grp, "series", len(ser), "seeds", seeds, "persons", len({str(s.patient_id.iloc[0]) for s in ser})); return out
FEATS = {"V0": [c for c in COLNAMES if c not in CLOCK + CTX], "V1": [c for c in COLNAMES if c not in CLOCK + CTX[5:]], "V2": [c for c in COLNAMES if c not in CLOCK]}
CI = {k: [COLNAMES.index(c) for c in v] for k, v in FEATS.items()}
VARS = {"V0": ("V0", False), "V1": ("V1", False), "V2": ("V2", False), "V1p": ("V1", True), "V2p": ("V2", True)}
def persist(passed, ser, row):
    """alarm only where the previous row of the same series also passed (rows are sorted by series then row; consecutive means row-1 passed)."""
    out = np.zeros(len(passed), bool); key = set(zip(ser[passed].tolist(), row[passed].tolist()))
    for k in np.flatnonzero(passed):
        if (int(ser[k]), int(row[k]) - 1) in key: out[k] = True
    return out

# ======================= T1: attack-ending check (DEV1 only; no test persons, no training, no model change) =======================
"""Reuses the E28 pipeline code above unchanged (stage 1 clock-free retrain, locked filter V2p, locked thresholds in results/e28_locked.json).
DEV1 = validation-role persons group 1, injection seed 300 (the set E28 designed on). DEV2 is NOT used (confirmation was run once).
Scoring variants for 'detected' (all use the 60-min-from-onset cap):
  CUR  : alarm in [start, min(end + 30 min, start + 60)]       (current rule, src/evaluate.py:101-104)
  LE   : alarm in [start, min(end,            start + 60)]     alarms at or before the last manipulated reading
  LT   : alarm in [start, min(end - 1 step,   start + 60)]     strictly before the last manipulated reading (sensitivity)
Alarm = cascade/stage-1 alarm stream only (device timeout off, as in the headline tables)."""
THR_S = json.load(open("results/e28_screener.json"))["THR_S"]; locked = json.load(open("results/e28_locked.json")); best = locked["design"]
models = {}
for v in FEATS:
    p_ = f"results/timefix/e28_filter_{v}.json"
    if os.path.exists(p_): m = xgb.XGBClassifier(); m.load_model(p_); models[v] = m
(o, e, R), = make_set("val", 8, PR.VAL_PICK_SEED, 1, (300,))
step_ = [r["step"] for r in R]; pid_ = [str(s.patient_id.iloc[0]) for s in o]; off = np.r_[0, np.cumsum([len(r["p"]) for r in R])]
sel = [np.flatnonzero((r["p"] >= THR_S) & r["valid"]) for r in R]; X, SER, ROW = rows_matrix(o, R, sel)
fv, pers = VARS[best]; s_ = models[fv].predict_proba(X[:, CI[fv]])[:, 1]
P_ = np.concatenate([r["p"] for r in R]); valid_ = np.concatenate([r["valid"] for r in R])
STREAMS = {}
for tg in (0.2, 0.1):
    t = locked["threshold_index"][f"cascade__{best}@{tg}"]["value"]; pas = s_ >= t; pas = persist(pas, SER, ROW) if pers else pas
    STREAMS[f"cascade@{tg}"] = (SER[pas], ROW[pas])
    tv = locked["threshold_index"][f"stage1_alone@{tg}"]["value"]; hit = np.flatnonzero(valid_ & (P_ >= tv)); ser = np.searchsorted(off, hit, side="right") - 1
    STREAMS[f"stage1_alone@{tg}"] = (ser, hit - off[ser])
GRACE = np.timedelta64(E.GRACE_MIN, "m"); CAP = np.timedelta64(E.DETECT_WITHIN_MIN, "m"); M15 = np.timedelta64(15, "m")
ev_rows, ep_rows, jump_rows, chk = [], [], [], []
for name, (ser, row) in STREAMS.items():
    for i, (s, ev) in enumerate(zip(o, e)):
        al = np.zeros(len(s), bool); al[row[ser == i]] = True; ts = s.timestamp.to_numpy(); step = np.timedelta64(int(step_[i]), "m")
        r0 = E.evaluate_series(s, ev, al)
        eps_ = E.episodes(al, ts, int(step_[i])); inw0 = np.zeros(len(s), bool)           # variant FA0: attribution window WITHOUT the 30-min grace after the end
        for ex in ev.itertuples():
            a0, a1 = E.attribution_window(ex, grace=np.timedelta64(0, "m")); inw0 |= (ts >= a0) & (ts <= a1)
        chk.append(dict(stream=name, pid=pid_[i], n_eps=r0["n_eps"], true_cur=r0["true_eps"], true_nograce=int(sum(inw0[a:b + 1].any() for a, b in eps_)), days=r0["n_days"]))
        for ex in ev.itertuples():
            st = np.datetime64(ex.start); en = np.datetime64(ex.end); cap = st + CAP
            def det(end_lim): 
                w = al & (ts >= st) & (ts <= min(end_lim, cap)); k = np.flatnonzero(w)
                return bool(len(k)), (float((ts[k[0]] - st) / np.timedelta64(1, "m")) if len(k) else np.nan)
            cur, dcur = det(en + GRACE); le, dle = det(en); lt, dlt = det(en - step)
            dur = float((en - st) / np.timedelta64(1, "m"))
            ev_rows.append(dict(stream=name, pid=pid_[i], rate=int(step_[i]), type=ex.type, event_id=ex.event_id, dur_min=dur, cur=cur, le=le, lt=lt, delay_cur=dcur,
                                caught_only_after_end=bool(cur and not le), caught_in_grace_15=bool(cur and not le and dcur is not None and (np.datetime64(ex.start) + np.timedelta64(int(round(dcur)), "m")) <= en + M15)))
        # alarm-episode view: first reading of each episode that overlaps an attribution window; is it within 15 min after that event's end?
        for a, b in E.episodes(al, ts, int(step_[i])):
            att = None
            for ex in ev.itertuples():
                a0, a1 = E.attribution_window(ex)
                if (ts[a] <= a1) and (ts[b] >= a0): att = ex; break
            if att is None: continue
            en = np.datetime64(att.end); ep_rows.append(dict(stream=name, pid=pid_[i], type=att.type, start_after_end=bool(ts[a] > en), start_within_15_after_end=bool((ts[a] > en) and (ts[a] <= en + M15)),
                                                           within_15_before_or_at_end=bool(ts[a] <= en)))
for s, ev in zip(o, e):                                          # size of the step at the end of each event (injected offset on the last event reading)
    tr = s.glucose_mgdl.to_numpy(float); ob = s.glucose_obs.to_numpy(float); ts = s.timestamp.to_numpy()
    for ex in ev.itertuples():
        j = int(np.searchsorted(ts, np.datetime64(ex.end)));
        if j < len(s) and ts[j] == np.datetime64(ex.end) and not np.isnan(ob[j]) and not np.isnan(tr[j]):
            nxt = ob[j + 1] - tr[j + 1] if j + 1 < len(s) and not np.isnan(ob[j + 1]) else np.nan
            jump_rows.append(dict(type=ex.type, offset_last=ob[j] - tr[j], offset_next=nxt))
EV_ = pd.DataFrame(ev_rows); EP_ = pd.DataFrame(ep_rows); JP = pd.DataFrame(jump_rows)
EV_.to_csv("results/t1_event_scores.csv.gz", index=False); EP_.to_csv("results/t1_true_episodes.csv.gz", index=False)
# --- consistency check with the logged E28 DEV1 counts (same data, same thresholds: recall and counts should reproduce)
D1 = pd.read_csv("results/e28_design_counts.csv.gz")
for name in STREAMS:
    mname = f"cascade__{best}" if name.startswith("cascade") else "stage1_alone"; idx = locked["threshold_index"][f"{mname}@{name.split('@')[1]}"]["index"]
    c = D1[(D1.model == mname) & (D1.g == idx)]; ev_ = c[c.type != "__fa__"]; mine = EV_[EV_.stream == name]
    print("CHECK", name, "E28 design counts: events", int(ev_.n_events.sum()), "detected", int(ev_.n_det.sum()), "| here: events", len(mine), "detected(CUR)", int(mine.cur.sum()))
# --- patient-level bootstrap per type
pids = np.array(sorted(EV_.pid.unique())); rng = np.random.default_rng(PR.BOOT_SEED); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float)
ci = lambda b: (float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))); out = []
for name in STREAMS:
    X0 = EV_[EV_.stream == name]
    for typ in ["ALL (no drift)"] + sorted(X0.type.unique()):
        x = X0 if typ.startswith("ALL") else X0[X0.type == typ]
        if typ.startswith("ALL"): x = x[x.type != "drift"]
        g = x.groupby("pid"); n = g.size().reindex(pids).fillna(0).to_numpy(); k = {v: g[v].sum().reindex(pids).fillna(0).to_numpy() for v in ("cur", "le", "lt")}
        r = {v: (W @ k[v]) / np.maximum(W @ n, 1) for v in k}; pt = {v: k[v].sum() / max(n.sum(), 1) for v in k}
        dl = r["le"] - r["cur"]; dt = r["lt"] - r["cur"]
        out.append(dict(stream=name, type=typ, n_events=int(n.sum()), n_persons=int((n > 0).sum()), recall_current=pt["cur"], cur_lo=ci(r["cur"])[0], cur_hi=ci(r["cur"])[1],
                        recall_before_end=pt["le"], le_lo=ci(r["le"])[0], le_hi=ci(r["le"])[1], diff_before_end=pt["le"] - pt["cur"], diff_lo=ci(dl)[0], diff_hi=ci(dl)[1],
                        recall_strictly_before_end=pt["lt"], diff_strict=pt["lt"] - pt["cur"], diff_strict_lo=ci(dt)[0], diff_strict_hi=ci(dt)[1],
                        events_caught_only_after_end=int(x.caught_only_after_end.sum()), share_of_detected_only_after_end=float(x.caught_only_after_end.sum() / max(x.cur.sum(), 1))))
T1 = pd.DataFrame(out); T1.to_csv("results/t1_attack_end_recall.csv", index=False)
# --- share of true alarm episodes that start within 15 min after the event end
sh = []
for name in STREAMS:
    Y = EP_[EP_.stream == name]
    for typ in ["ALL"] + sorted(Y.type.unique()):
        y = Y if typ == "ALL" else Y[Y.type == typ]; pid_e = y.groupby("pid"); n = pid_e.size().reindex(pids).fillna(0).to_numpy(); k = pid_e.start_within_15_after_end.sum().reindex(pids).fillna(0).to_numpy(); k2 = pid_e.start_after_end.sum().reindex(pids).fillna(0).to_numpy()
        b = (W @ k) / np.maximum(W @ n, 1); sh.append(dict(stream=name, type=typ, true_episodes=int(n.sum()), share_start_within_15min_after_end=k.sum() / max(n.sum(), 1), lo=ci(b)[0], hi=ci(b)[1], share_start_after_end_any=k2.sum() / max(n.sum(), 1)))
SH = pd.DataFrame(sh); SH.to_csv("results/t1_share_after_end.csv", index=False)
JP.groupby("type").agg(n=("offset_last", "size"), median_abs_offset_last_reading=("offset_last", lambda v: float(np.nanmedian(np.abs(v)))), median_abs_offset_next_reading=("offset_next", lambda v: float(np.nanmedian(np.abs(v))))).to_csv("results/t1_end_jump_size.csv")
# --- variant FA0: false alarms per patient-day if alarms after the event end no longer count as true (attribution window without grace)
CK = pd.DataFrame(chk); fa = []
for name in STREAMS:
    c = CK[CK.stream == name].groupby("pid").sum(numeric_only=True).reindex(pids).fillna(0)
    f_cur = (c.n_eps - c.true_cur).to_numpy(); f_ng = (c.n_eps - c.true_nograce).to_numpy(); d = c.days.to_numpy()
    b_cur = (W @ f_cur) / np.maximum(W @ d, 1e-9); b_ng = (W @ f_ng) / np.maximum(W @ d, 1e-9); b_d = b_ng - b_cur
    fa.append(dict(stream=name, episodes=int(c.n_eps.sum()), fa_per_day_current=f_cur.sum() / d.sum(), cur_lo=ci(b_cur)[0], cur_hi=ci(b_cur)[1], fa_per_day_no_grace=f_ng.sum() / d.sum(), ng_lo=ci(b_ng)[0], ng_hi=ci(b_ng)[1],
                   diff=(f_ng.sum() - f_cur.sum()) / d.sum(), diff_lo=ci(b_d)[0], diff_hi=ci(b_d)[1], episodes_reclassified=int(f_ng.sum() - f_cur.sum())))
pd.DataFrame(fa).to_csv("results/t1_fa_without_grace.csv", index=False); print(pd.DataFrame(fa).round(3).to_string(index=False))
pd.set_option("display.width", 250); print(T1[T1.stream == "cascade@0.2"].round(3).to_string(index=False)); print(SH[SH.stream == "cascade@0.2"].round(3).to_string(index=False))
