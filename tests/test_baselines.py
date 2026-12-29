import numpy as np, pandas as pd
from src import baselines as B, evaluate as E, inject as I
from tests.test_inject import synth


def noisy(seed, days=10, step=5):
    df = synth(days, step, pid=f"p{seed}")
    rng = np.random.default_rng(seed)
    df["glucose_mgdl"] = df.glucose_mgdl + rng.normal(0, 3, len(df))
    return df


def test_kalman_fit_normalises_innovations_and_flags_bias():
    tr = [noisy(i) for i in range(6)]
    kf = B.fit_kalman(tr, 5)
    z, _ = B.innovations(tr, kf, col="glucose_mgdl")
    assert 0.8 < np.nanmean(np.concatenate(z) ** 2) < 1.2
    s = noisy(99); s["glucose_obs"] = s.glucose_mgdl; s.loc[1000:1100, "glucose_obs"] += 60
    (zz,), _ = B.innovations([s], kf)
    al = B.cusum(zz) | B.kalman_chi2(zz, 5)
    assert al[1000:1110].any() and not al[:900].mean() > 0.05


def test_chi2_alarm_rate_on_clean_data_is_low():
    tr = [noisy(i) for i in range(6)]; kf = B.fit_kalman(tr, 5)
    te = noisy(50); te["glucose_obs"] = te.glucose_mgdl
    (z,), _ = B.innovations([te], kf)
    assert B.kalman_chi2(z, 5).mean() < 0.05


def test_kalman_handles_nan_and_breaks():
    s = noisy(3); s["glucose_obs"] = s.glucose_mgdl; s.loc[200:260, "glucose_obs"] = np.nan
    kf = dict(q=0.01, r=9.0, step=5)
    (z,), (rate,) = B.innovations([s], kf)
    assert np.isnan(z[200:261]).all() and np.isfinite(z[262])


def test_evaluate_event_and_false_alarm_logic():
    s = synth(2, 5); s["glucose_obs"] = s.glucose_mgdl
    ev = pd.DataFrame([dict(event_id=0, patient_id="p1", device="d", start=s.timestamp[100], end=s.timestamp[120],
                            type="bias", parameters="{}", **{"class": "attack"})])
    al = np.zeros(len(s), bool); al[105] = True; al[400] = True          # one hit, one false episode
    r = E.summarise([s], [ev], [al])["flat"]
    assert r["event_recall"] == 1 and r["delay_median_min"] == 25 and np.isclose(r["false_alarms_per_day"], 0.5)
    assert r["precision"] == 0.5
    al2 = np.zeros(len(s), bool); al2[90] = True                          # alarm before the event does not count
    assert E.summarise([s], [ev], [al2])["flat"]["event_recall"] == 0


def test_iforest_runs_and_alarm_rate_controlled():
    tr = [noisy(i) for i in range(4)]
    m = B.IForest(5, fp_rate=0.01).fit(tr)
    te = noisy(77); te["glucose_obs"] = te.glucose_mgdl
    (a,) = m.alarms([te])
    assert a.mean() < 0.06


def test_detection_must_come_within_60_min_and_late_alarms_do_not_count_as_true():
    s = synth(4, 5); s["glucose_obs"] = s.glucose_mgdl
    st, en = s.timestamp[100], s.timestamp[100 + 12 * 24 * 2]          # a 2-day event (drift-like)
    ev = pd.DataFrame([dict(event_id=0, patient_id="p1", device="d", start=st, end=en, type="drift",
                            parameters="{}", **{"class": "fault"})])
    late = np.zeros(len(s), bool); late[100 + 12 * 20] = True           # alarm 20 h after onset
    r = E.summarise([s], [ev], [late])["flat"]
    assert r["event_recall"] == 0 and r["event_recall_any"] == 1       # old definition would call it caught
    assert r["precision"] == 0 and np.isclose(r["false_alarms_per_day"], 1 / 4)   # chance alarm is a FALSE alarm now
    early = np.zeros(len(s), bool); early[100 + 6] = True              # 30 min after onset
    r = E.summarise([s], [ev], [early])["flat"]
    assert r["event_recall"] == 1 and r["delay_median_min"] == 30 and r["precision"] == 1


def test_alarm_during_active_short_event_is_true_but_not_in_multi_day_drift():
    s = synth(4, 5); s["glucose_obs"] = s.glucose_mgdl
    mk = lambda i, j, typ: pd.DataFrame([dict(event_id=0, patient_id="p1", device="d", start=s.timestamp[i], end=s.timestamp[j],
                                              type=typ, parameters="{}", **{"class": "attack"})])
    al = np.zeros(len(s), bool); al[100 + 24] = True                      # alarm 2 h into a 3 h event
    r = E.summarise([s], [mk(100, 136, "bias")], [al])["flat"]
    assert r["event_recall"] == 0 and r["precision"] == 1 and r["false_alarms_per_day"] == 0   # late for recall, but TRUE
    r = E.summarise([s], [mk(100, 100 + 12 * 24 * 2, "drift")], [al])["flat"]                  # same alarm in a 2-day event
    assert r["precision"] == 0 and r["false_alarms_per_day"] > 0


def test_two_sensor_pairing_uses_native_samples_and_allowance():
    from src import twosensor as T
    t = pd.date_range("2024-01-01", periods=8, freq="15min")
    lib = pd.DataFrame(dict(timestamp=t, glucose_mgdl=[100.0] * 8, device="Libre", is_gap=False))
    td = pd.date_range("2024-01-01", periods=24, freq="5min")
    dex = pd.DataFrame(dict(timestamp=td, glucose_mgdl=[100.0 + 50] * 12 + [100.0 + 70] * 12, device="Dexcom", is_gap=False))
    p = T.pair_sensors(pd.concat([lib, dex]))
    assert len(p) == 8 and (p["diff"] >= 50).all()
    d = T.disagreement(p)
    assert d[:4].sum() == 0 and d[4:].all()          # offset 50 tolerated, 70 > 58.7 flagged


def test_endless_alarm_is_not_one_episode():
    """An always-on alarm must produce many alarms (one per MAX_EPISODE_MIN), not a single episode."""
    import numpy as np
    from src import evaluate as E
    ts = (np.datetime64("2024-01-01T00:00") + np.arange(288) * np.timedelta64(5, "m"))
    eps = E.episodes(np.ones(288, bool), ts, 5)
    assert len(eps) == 24 and eps[0] == (0, 11) and eps[1][0] == 12
    assert len(E.episodes(np.r_[np.ones(6, bool), np.zeros(282, bool)], ts, 5)) == 1       # a 30-min alarm stays one alarm


def test_device_timeout_one_alarm_per_gap():
    import numpy as np, pandas as pd
    from src import evaluate as E
    ts = pd.date_range("2024-01-01", periods=40, freq="5min"); g = np.full(40, 100.0); g[5:9] = np.nan; g[15:30] = np.nan      # 20-min gap and 75-min gap
    s = pd.DataFrame(dict(timestamp=ts, glucose_obs=g, sampling_min=5))
    a = E.timeout_alarm(s, 30.0)
    assert a.sum() == 1 and a[14 + 6]                 # the short gap never reaches 30 min; the long one alarms once, 30 min after its start
    assert E.timeout_alarm(s.assign(glucose_obs=np.nan), 30.0).sum() == 0     # no valid reading yet: nothing to time out
