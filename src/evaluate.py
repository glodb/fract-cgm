"""Event-level and reading-level metrics for per-reading alarm streams.

Definitions (all times in minutes, so they work at 5 and 15 min):
  alarm episode   : consecutive alarm readings; episodes closer than MERGE_MIN are merged; an episode longer than MAX_EPISODE_MIN is cut
                    into pieces of at most that length (each piece is one alarm).
  detection window: [event start, min(event end + GRACE_MIN, event start + DETECT_WITHIN_MIN)]  (60 min from onset)
  detected event  : at least one alarm reading in the detection window (so long events cannot be 'caught' by a chance
                    alarm days later; slow drift is therefore mostly NOT detected by design).
  detection delay : first such alarm time - event start (detected events only).
  event_recall_any: SECONDARY, old definition: any alarm in [start, end + GRACE_MIN]. Inflated for long events.
  attribution win : where an alarm counts as TRUE: the whole event window [start, end + GRACE_MIN] if the event lasts at most
                    ATTRIBUTION_CAP_MIN (6 h, the longest non-drift event: the data are really wrong all along), otherwise
                    only the detection window (multi-day drift starts at ~0 offset, so later alarms cannot be attributed to it).
  false alarm     : an episode that does not overlap any attribution window.
  precision       : episodes overlapping an attribution window / all episodes.
  per-reading TPR/FPR: over readings that exist (non-NaN observation); positive = inside [start, end + GRACE_MIN].
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd

GRACE_MIN = 30
MERGE_MIN = 30
ATTRIBUTION_CAP_MIN = 360
DETECT_WITHIN_MIN = 60   # an event counts as caught only if an alarm comes within this many minutes of onset
ATTENUATED_MGDL = 10.0   # a PISA reading counts as 'materially attenuated' if true - observed >= this


MAX_EPISODE_MIN = 60     # an alarm that lasts longer counts as a NEW alarm every 60 minutes (otherwise one endless alarm = one episode and looks perfect)


def episodes(alarm: np.ndarray, ts: np.ndarray, step: int):
    """Alarm episodes: alarm readings closer than MERGE_MIN are merged; an episode is cut into pieces of at most MAX_EPISODE_MIN
    (found 2026-12-21: without the cut an always-on alarm scored recall 0.93 at 0.24 false alarms per day)."""
    idx = np.flatnonzero(alarm)
    if len(idx) == 0:
        return []
    merged, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if (ts[i] - ts[b]) / np.timedelta64(1, "m") <= MERGE_MIN:
            b = i
        else:
            merged.append((a, b)); a = b = i
    merged.append((a, b))
    eps = []
    for a, b in merged:
        cur = a
        for i in idx[(idx > a) & (idx <= b)]:
            if (ts[i] - ts[cur]) / np.timedelta64(1, "m") >= MAX_EPISODE_MIN:
                eps.append((cur, i - 1)); cur = i
        eps.append((cur, b))
    return eps


# ---------------------------------------------------------------- device-level dropout timeout
# DEFAULT: OFF (headline tables are detector-only, dropout reported separately). Switch on with environment DEVICE_TIMEOUT=on, which applies the
# same rule to every method (see scripts/run_baselines_matched.py with FIXED_THRESHOLDS).
# A watchdog that every detector gets for free: if no valid reading has arrived for TIMEOUT_MIN minutes, alarm (checked at every scheduled
# sample time, also when the reading is missing). It is a device-level rule, not a learned detection. The value per sampling rate is chosen
# on VALIDATION persons by scripts/select_timeout.py (results/device_timeout.json); natural sensor gaps that turn out harmless count as false
# alarms. Applied inside evaluate_series for every method, so baselines, Baysal, stage 1 and the combinations are all treated the same.
import os as _os
TIMEOUT_MIN: dict = {}


def load_timeout(path="results/device_timeout.json"):
    TIMEOUT_MIN.clear()
    if _os.environ.get("DEVICE_TIMEOUT", "off") == "on" and _os.path.exists(path):
        TIMEOUT_MIN.update({int(k): float(v) for k, v in json.load(open(path))["timeout_min"].items()})


load_timeout()
_TO_CACHE: dict = {}


def timeout_alarm(s: pd.DataFrame, timeout_min: float | None = None) -> np.ndarray:
    """True at the first scheduled sample time at which no valid reading has arrived for >= timeout minutes (one alarm per gap, not one per missing reading)."""
    step = int(s.sampling_min.iloc[0]); T = TIMEOUT_MIN.get(step) if timeout_min is None else timeout_min
    if T is None:
        return np.zeros(len(s), bool)
    key = (id(s), len(s), T)
    if key in _TO_CACHE:
        return _TO_CACHE[key]
    g = s.glucose_obs.to_numpy(float); valid = ~np.isnan(g)
    t = (s.timestamp - s.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 60
    last = pd.Series(np.where(valid, t, np.nan)).ffill().to_numpy()
    el = t - last                                                    # minutes since the last valid reading (NaN before the first one)
    prev = np.r_[np.nan, el[:-1]]
    out = (~valid) & ~np.isnan(el) & (el >= T - 1e-9) & ~(prev >= T - 1e-9)   # ONE alarm per gap, at the moment the timeout elapses
    if len(_TO_CACHE) > 5000:
        _TO_CACHE.clear()
    _TO_CACHE[key] = out
    return out


def full_alarm(alarm: np.ndarray, s: pd.DataFrame) -> np.ndarray:
    """The alarm stream of a detector plus the device-level timeout."""
    return alarm | timeout_alarm(s)


def detection_window(e, grace=np.timedelta64(GRACE_MIN, "m")):
    st = np.datetime64(e.start)
    return st, min(np.datetime64(e.end) + grace, st + np.timedelta64(DETECT_WITHIN_MIN, "m"))


def attribution_window(e, grace=np.timedelta64(GRACE_MIN, "m")):
    st = np.datetime64(e.start); en = np.datetime64(e.end) + grace
    if (np.datetime64(e.end) - st) / np.timedelta64(1, "m") > ATTRIBUTION_CAP_MIN:
        return detection_window(e)
    return st, en


def evaluate_series(s: pd.DataFrame, ev: pd.DataFrame, alarm: np.ndarray) -> dict:
    ts = s.timestamp.to_numpy(); step = int(s.sampling_min.iloc[0])
    alarm = full_alarm(alarm, s)
    grace = np.timedelta64(GRACE_MIN, "m")
    rows = []
    in_win = np.zeros(len(s), bool); in_event = np.zeros(len(s), bool)
    for e in ev.itertuples():
        st, en_det = detection_window(e)
        en_any = np.datetime64(e.end) + grace
        hit = np.flatnonzero(alarm & (ts >= st) & (ts <= en_det))
        hit_any = alarm & (ts >= st) & (ts <= en_any)
        rows.append(dict(event_id=e.event_id, type=e.type, detected=len(hit) > 0, detected_any=bool(hit_any.any()),
                         delay_min=float((ts[hit[0]] - st) / np.timedelta64(1, "m")) if len(hit) else np.nan))
        a0, a1 = attribution_window(e)
        in_win |= (ts >= a0) & (ts <= a1)
        in_event |= (ts >= st) & (ts <= en_any)
    ev_rows = pd.DataFrame(rows)
    if len(ev):
        ev_rows["cls"] = ev["class"].to_numpy()
    eps = episodes(alarm, ts, step)
    true_ep = sum(in_win[a:b + 1].any() for a, b in eps)
    valid = ~np.isnan(s.glucose_obs.to_numpy())
    pos = in_event & valid; neg = ~in_event & valid
    return dict(events=ev_rows, n_eps=len(eps), true_eps=int(true_ep), n_days=int(s.timestamp.dt.normalize().nunique()),
                tp=int((alarm & pos).sum()), fn=int((~alarm & pos).sum()),
                fp=int((alarm & neg).sum()), tn=int((~alarm & neg).sum()))


def summarise(series: list[pd.DataFrame], evs: list[pd.DataFrame], alarms: list[np.ndarray]) -> dict:
    """Pooled metrics + per-person spread. Returns dict of flat numbers and a per-type table."""
    per, all_ev = [], []
    for s, e, a in zip(series, evs, alarms):
        r = evaluate_series(s, e, a); r["pid"] = s.patient_id.iloc[0]
        if len(r["events"]):
            r["events"]["pid"] = r["pid"]; all_ev.append(r["events"])
        per.append(r)
    ev = pd.concat(all_ev, ignore_index=True) if all_ev else pd.DataFrame(columns=["detected", "detected_any", "delay_min", "type", "pid", "cls"])
    n_eps = sum(r["n_eps"] for r in per); true_eps = sum(r["true_eps"] for r in per)
    days = sum(r["n_days"] for r in per)
    tp, fn, fp, tn = (sum(r[k] for r in per) for k in ("tp", "fn", "fp", "tn"))
    recall = ev.detected.mean() if len(ev) else np.nan
    recall_any = ev.detected_any.mean() if len(ev) else np.nan
    prec = true_eps / n_eps if n_eps else np.nan
    f1 = 2 * prec * recall / (prec + recall) if prec == prec and recall == recall and (prec + recall) > 0 else np.nan
    pp = pd.DataFrame([dict(pid=r["pid"], fa=(r["n_eps"] - r["true_eps"]), days=r["n_days"]) for r in per]) \
        .groupby("pid").sum()
    per_rec = ev.groupby("pid").detected.mean() if len(ev) else pd.Series(dtype=float)
    flat = dict(n_series=len(series), n_events=len(ev), n_days=days,
                event_recall=recall, event_recall_any=recall_any,
                event_recall_ex_drift=ev[ev.type != 'drift'].detected.mean() if len(ev) else np.nan, event_recall_ex_dropout=ev[ev.type != 'dropout'].detected.mean() if len(ev) else np.nan, delay_median_min=ev.delay_min.median() if len(ev) else np.nan,
                delay_mean_min=ev.delay_min.mean() if len(ev) else np.nan,
                false_alarms_per_day=(n_eps - true_eps) / days if days else np.nan,
                precision=prec, f1=f1, reading_tpr=tp / (tp + fn) if tp + fn else np.nan,
                reading_fpr=fp / (fp + tn) if fp + tn else np.nan,
                per_person_recall_sd=per_rec.std(), per_person_fa_per_day_sd=(pp.fa / pp.days).std())
    by_type = ev.groupby("type").agg(n=("detected", "size"), recall=("detected", "mean"), recall_any=("detected_any", "mean"),
                                     delay_median_min=("delay_min", "median")) if len(ev) else pd.DataFrame()
    per_series = pd.DataFrame([dict(pid=r["pid"], n_events=len(r["events"]),
                                    n_det=int(r["events"].detected.sum()) if len(r["events"]) else 0,
                                    n_det_any=int(r["events"].detected_any.sum()) if len(r["events"]) else 0,
                                    n_events_xd=int((r["events"].type != "drift").sum()) if len(r["events"]) else 0,
                                    n_det_xd=int(r["events"][r["events"].type != "drift"].detected.sum()) if len(r["events"]) else 0,
                                    n_events_xo=int((r["events"].type != "dropout").sum()) if len(r["events"]) else 0,
                                    n_det_xo=int(r["events"][r["events"].type != "dropout"].detected.sum()) if len(r["events"]) else 0,
                                    n_eps=r["n_eps"], true_eps=r["true_eps"], days=r["n_days"],
                                    tp=r["tp"], fn=r["fn"], fp=r["fp"], tn=r["tn"]) for r in per])
    return dict(flat=flat, by_type=by_type, per_series=per_series)


def pisa_counts(s: pd.DataFrame, e: pd.DataFrame, al: np.ndarray) -> dict:
    """Counts for ONE series for a PISA-only (attenuation) detector."""
    grace = np.timedelta64(GRACE_MIN, "m")
    ts = s.timestamp.to_numpy(); step = int(s.sampling_min.iloc[0])
    win = {k: np.zeros(len(s), bool) for k in ("pisa", "other")}
    up_ids, n_pisa, det, delays = set(), 0, 0, []
    for ev in e.itertuples():
        st, en = detection_window(ev)
        m = (ts >= st) & (ts <= en)
        a0, a1 = attribution_window(ev); ma = (ts >= a0) & (ts <= a1)
        is_att = ev.type == "pisa" and json.loads(ev.parameters).get("direction", "down") == "down"   # attenuations only
        if ev.type == "pisa" and not is_att:
            up_ids.add(ev.event_id)
        win["pisa" if is_att else "other"] |= ma
        if is_att:
            n_pisa += 1; hit = np.flatnonzero(al & m)
            if len(hit):
                det += 1; delays.append(float((ts[hit[0]] - st) / np.timedelta64(1, "m")))
    c = dict(n_pisa=n_pisa, det=det, pisa_hit=0, other_hit=0, false=0, days=int(s.timestamp.dt.normalize().nunique()))
    for a_, b_ in episodes(al, ts, step):
        sl = slice(a_, b_ + 1)
        if win["pisa"][sl].any(): c["pisa_hit"] += 1
        elif win["other"][sl].any(): c["other_hit"] += 1
        else: c["false"] += 1
    valid = ~np.isnan(s.glucose_obs.to_numpy())
    lab = s.label_type.to_numpy()
    pos = (lab == "pisa") & ~s.event_id.isin(up_ids).to_numpy() & valid; neg = (lab == "normal") & valid
    night = (s.timestamp.dt.hour < 8).to_numpy()                          # 00:00-07:59, as in the PISA night definition
    dev = (s.glucose_mgdl - s.glucose_obs).to_numpy() >= ATTENUATED_MGDL  # materially attenuated readings
    c.update(tp=int((al & pos).sum()), fn=int((~al & pos).sum()), fp=int((al & neg).sum()), tn=int((~al & neg).sum()),
             n_tp=int((al & pos & night).sum()), n_fn=int((~al & pos & night).sum()),
             n_fp=int((al & neg & night).sum()), n_tn=int((~al & neg & night).sum()),
             a_tp=int((al & pos & dev).sum()), a_fn=int((~al & pos & dev).sum()), delays=delays)
    return c


def summarise_pisa_target(series, evs, alarms) -> dict:
    """Evaluation of a PISA-only detector (Baysal). Positives = downward PISA events; an alarm episode is
      pisa_hit   if it overlaps a PISA event window [start, end+grace],
      other_hit  if it overlaps only some other (non-PISA) event,
      false      if it overlaps no event.
    Precision = pisa_hit / (pisa_hit + false). Reading level (to set beside the published TPR/FPR): positive =
    readings inside downward PISA events, negative = readings labelled normal; NaN observations are skipped.
    Returns the pooled metrics plus `per_series` counts (for patient-level bootstrap)."""
    rows = []
    for s, e, al in zip(series, evs, alarms):
        c = pisa_counts(s, e, al); c["pid"] = str(s.patient_id.iloc[0]); rows.append(c)
    P = pd.DataFrame(rows)
    tot = P.drop(columns=["delays", "pid"]).sum()
    delays = [d for r in rows for d in r["delays"]]
    rec = tot.det / tot.n_pisa if tot.n_pisa else np.nan
    prec = tot.pisa_hit / (tot.pisa_hit + tot.false) if tot.pisa_hit + tot.false else np.nan
    pct = lambda a_, b_: 100 * a_ / (a_ + b_) if a_ + b_ else np.nan
    flat = dict(n_pisa_events=int(tot.n_pisa), pisa_recall=rec,
                pisa_delay_median_min=float(np.median(delays)) if delays else np.nan,
                false_alarms_per_day=tot.false / tot.days if tot.days else np.nan,
                other_event_episodes_per_day=tot.other_hit / tot.days if tot.days else np.nan,
                precision_pisa=prec, f1_pisa=2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else np.nan,
                reading_tpr_pct=pct(tot.tp, tot.fn), reading_fpr_pct=pct(tot.fp, tot.tn),
                night_reading_tpr_pct=pct(tot.n_tp, tot.n_fn), night_reading_fpr_pct=pct(tot.n_fp, tot.n_tn),
                attenuated_reading_tpr_pct=pct(tot.a_tp, tot.a_fn))
    flat["per_series"] = P.drop(columns=["delays"])
    return flat
