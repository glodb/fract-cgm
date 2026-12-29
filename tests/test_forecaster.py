import numpy as np
from src import forecaster as Fc


def test_samples_need_complete_regular_history_and_target_is_next_reading():
    step = 5; n = 40
    g = np.arange(n, dtype=float) + 100; ts = (np.datetime64("2024-01-01T00:00") + np.arange(n) * np.timedelta64(step, "m"))
    g[20] = np.nan                                     # a hole: no sample whose history or target touches index 20
    X, y, idx = Fc.make_samples(g, ts, step)
    assert 20 not in idx and not any(20 in range(i - 12, i) for i in idx)
    i = idx[0]; assert np.isclose(y[0] * Fc.SCALE, g[i] - g[i - 1]) and np.isclose(X[0, -1] * 100, g[i - 1])
    assert X.shape[1] == Fc.n_hist(step)


def test_forecast_features_are_causal_and_flag_a_jump():
    import pandas as pd
    step = 5; n = 80
    g = 120 + np.zeros(n); ts = np.datetime64("2024-01-01T00:00") + np.arange(n) * np.timedelta64(step, "m")
    s = pd.DataFrame(dict(timestamp=ts, glucose_obs=g, sampling_min=step))
    # a net that always predicts "no change" (persistence) = zero final layer
    net = Fc.Forecaster(Fc.n_hist(step))
    for p in net.parameters(): p.data.zero_()
    f = Fc.features([s], {step: net})[0]
    g2 = g.copy(); g2[60:] += 40
    f2 = Fc.features([s.assign(glucose_obs=g2)], {step: net})[0]
    assert np.allclose(f.fc_res[:60], f2.fc_res[:60])                      # nothing before the jump changes (causal)
    assert f2.fc_res[60] > 3.9 and abs(f2.fc_res[62]) < 1e-5 and f2.fc_absmax60[62] > 3.9


def test_linear_forecaster_recovers_a_linear_rule_and_features_get_suffix():
    import pandas as pd
    rng = np.random.default_rng(0); X = rng.normal(size=(500, 12)).astype(np.float32); w = rng.normal(size=12).astype(np.float32)
    y = (X @ w + 0.3).astype(np.float32); m = Fc.fit_linear(X, y)
    assert np.allclose(m(__import__("torch").from_numpy(X)).detach().numpy(), y, atol=1e-3)
    n = 60; s = pd.DataFrame(dict(timestamp=np.datetime64("2024-01-01T00:00") + np.arange(n) * np.timedelta64(5, "m"), glucose_obs=120.0 + np.arange(n) * 0.1, sampling_min=5))
    f = Fc.features([s], {5: Fc.fit_linear(X, y)}, "_lin")[0]
    assert list(f.columns) == Fc.FCL_COLS


def test_cnn_and_cnn_gru_forecasters_have_the_same_interface():
    import torch
    for step in (5, 15):
        n = Fc.n_hist(step)
        for arch in ("mlp", "cnn", "cnn_gru"):
            m = Fc.make_net(arch, n); out = m(torch.zeros(7, n))
            assert out.shape == (7,) and m.n_params() < 1000
