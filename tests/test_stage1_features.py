import numpy as np, pandas as pd
from src import stage1_features as F, baselines as B
from tests.test_inject import synth


def make(step=5, days=3, seed=0):
    s = synth(days, step, pid=f"f{seed}")
    s["glucose_obs"] = s.glucose_mgdl
    return s


def feats(s, step=5):
    kf = {step: dict(q=0.05, r=9.0, step=step)}; lim = {step: 4.0}
    return F.build_features([s], kf, lim)[0]


def test_shape_and_columns_both_rates():
    for step in (5, 15):
        X = feats(make(step), step)
        assert list(X.columns) == F.ALL_COLS and len(X) == len(make(step)) and np.isfinite(X.iloc[50:].to_numpy()).all()


def test_causal_no_future_leak():
    s = make(5, 3); X1 = feats(s)
    s2 = s.copy(); s2.loc[600:, "glucose_obs"] += 80                     # change only the future
    X2 = feats(s2)
    assert np.allclose(X1.iloc[:600].to_numpy(), X2.iloc[:600].to_numpy(), equal_nan=True)


def test_rules_fire_on_frozen_range_and_rate():
    s = make(5, 3); s.loc[300:330, "glucose_obs"] = 123.0
    X = feats(s); assert X.r_frozen[330] == 1 and X.r_frozen[295] == 0 and X.frozen_run_min[330] >= 30
    s = make(5, 3); s.loc[400, "glucose_obs"] = 400.0
    assert feats(s).r_range[400] == 1
    s = make(5, 3); s.loc[500:, "glucose_obs"] -= 60
    X = feats(s); assert X.r_rate[500] == 1 and X.rate_abs[500] > 1


def test_gap_handling():
    s = make(5, 3); s.loc[200:230, "glucose_obs"] = np.nan
    X = feats(s)
    assert X.since_valid_min[231] == 160 and X.since_valid_min[240] == 5
    assert X.miss60[225] > 0.5 and np.isfinite(X.to_numpy()[240:]).all()


def test_scaler_clip_and_nan():
    X = feats(make(5, 3)); sc = F.Scaler().fit([X]); Z = sc.transform(X)
    assert np.isfinite(Z).all() and np.abs(Z).max() <= 6
