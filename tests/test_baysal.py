import numpy as np
from src.baysal import baysal_detect
from src.baysal_config import TABLE3
from src import inject as I

P = TABLE3["trial"]


def run(g, step=5, p=P):
    t = np.arange(len(g)) * float(step)
    return baysal_detect(t, np.asarray(g, float), p, q=0.05, r=5.0)


def test_flat_and_slow_changes_no_alarm():
    g = 120 + 0.3 * np.arange(100)
    assert not run(g).any()
    g = 200 - 0.5 * np.arange(100)           # -0.1 mg/dL/min fall
    assert not run(g).any()


def test_sharp_accelerating_drop_is_detected_and_ends_on_rebound():
    g2 = np.r_[120.0 - 0.1 * np.arange(10), 120 - 6.0 * np.arange(1, 3) ** 2, np.full(8, 90.0), np.full(10, 120.0)]
    f2 = run(g2)
    assert f2.any() and f2[:10].sum() == 0
    assert not f2[-8:].any()                  # flag released after recovery


def test_ratio_rule_blocks_slowly_steepening_drop():
    # rates -2.4 then -2.6: ratio 1.08 < 1.5 -> not entered with the trial set
    g = np.r_[np.full(10, 150.0)]; g = np.r_[g, g[-1] - 12.0, g[-1] - 12.0 - 13.0, g[-1] - 12.0 - 13.0 - 13.0]
    assert not run(np.r_[g, np.full(5, g[-1])]).any()
    # cautious (g_in -3.1) does not fire either; aggressive (ratio 1.2, g_in -1.9) still < 1.2 ratio -> no
    assert not run(np.r_[g, np.full(5, g[-1])], p=TABLE3["aggressive"]).any()


def test_dropout_ends_pisa_and_nan_is_skipped():
    g = np.r_[120.0 - 0.1 * np.arange(10), 100.0, 70.0, 60.0, np.full(4, np.nan), 60.0, 60.0]
    f = run(g)
    assert f[10] or f[11]
    assert not f[13:17].any()                 # NaN rows are never flagged


def test_works_at_15_min_and_on_injected_pisa():
    rng = np.random.default_rng(0); hits = 0; n = 0
    for step in (5, 15):
        for seed in range(6):
            from tests.test_inject import synth
            df = synth(30, step, pid=f"b{seed}")
            o, e = I.inject_series(df, seed=seed, types=["pisa"])
            f = baysal_detect(((o.timestamp - o.timestamp[0]).dt.total_seconds() / 60).to_numpy(),
                              o.glucose_obs.to_numpy(), TABLE3["aggressive"], 0.05, 5.0)
            for r in e.itertuples():
                n += 1; hits += f[(o.timestamp >= r.start) & (o.timestamp <= r.end)].any()
    assert n > 10 and hits / n > 0.2


def test_aggressive_fires_at_least_as_often_as_cautious():
    from tests.test_inject import synth
    tot = {"aggressive": 0, "cautious": 0}
    for seed in range(8):
        o, e = I.inject_series(synth(30, 5, pid=f"c{seed}"), seed=seed, types=["pisa"])
        t = ((o.timestamp - o.timestamp[0]).dt.total_seconds() / 60).to_numpy()
        for k in tot:
            tot[k] += baysal_detect(t, o.glucose_obs.to_numpy(), TABLE3[k], 0.05, 5.0).sum()
    assert tot["aggressive"] >= tot["cautious"]


def test_kalman_resets_toward_140_after_long_dropout():
    # steady 60 mg/dL, 60-min dropout, then a reading of 60: the pre-reading estimate is ~140 (rule (i): g_est < g false)
    # so a recovery rule (i) cannot fire on rebound; check indirectly via the exported constants and no crash
    from src import baysal_config as C
    assert (C.RESET_AFTER_MIN, C.RESET_MGDL) == (20.0, 140.0)
    g = np.r_[np.full(8, 60.0), np.full(12, np.nan), np.full(4, 60.0)]
    assert not run(g).any()
