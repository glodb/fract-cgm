import json
import numpy as np, pandas as pd, pytest
from src import inject as I, inject_config as C


def synth(days=60, step=5, pid="p1", dev="d"):
    n = days * 1440 // step
    t = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) * step, unit="m")
    m = np.arange(n) * step % 1440
    g = 120 + 15 * np.sin(2 * np.pi * m / 1440)
    for h in (7, 12.5, 19):                                   # meals -> +70 mg/dL bump over ~2 h
        g += 70 * np.exp(-0.5 * ((m - h * 60 - 60) / 40) ** 2)
    g -= 75 * np.exp(-0.5 * ((m - 3 * 60) / 50) ** 2)         # nightly low (~ 45-60)
    g = np.clip(g, 40, 400)
    return pd.DataFrame(dict(dataset="x", patient_id=pid, device=dev, timestamp=t, glucose_mgdl=g,
                             sampling_min=step, is_gap=False, orig_unit="mg/dL"))


@pytest.mark.parametrize("step", [5, 15])
def test_reproducible(step):
    df = synth(20, step)
    a, ea = I.inject_series(df, seed=1); b, eb = I.inject_series(df, seed=1)
    assert a.glucose_obs.equals(b.glucose_obs) and ea.equals(eb)
    c, _ = I.inject_series(df, seed=2)
    assert not a.glucose_obs.equals(c.glucose_obs)


@pytest.mark.parametrize("typ", I.ALL_TYPES)
@pytest.mark.parametrize("step", [5, 15])
def test_each_type_is_injected_and_labelled(typ, step):
    df = synth(60, step)
    out, ev = I.inject_series(df, seed=3, types=[typ])
    assert len(ev) > 0 and set(ev.type) == {typ}
    assert set(ev["class"]) == {"fault" if typ in I.FAULTS else "attack"}
    assert {"patient_id", "start", "end", "class", "type", "parameters"} <= set(ev.columns)
    # observed differs from truth only inside labelled rows
    changed = ~np.isclose(out.glucose_obs, out.glucose_mgdl, equal_nan=True)
    assert (out.event_id[changed] >= 0).all()
    assert (out.label_class[out.event_id < 0] == "normal").all()
    assert changed.any()


def test_clean_day_fraction_about_70pct():
    df = synth(300, 15)
    out, ev = I.inject_series(df, seed=4)
    day = out.timestamp.dt.normalize()
    dirty = out.groupby(day).event_id.apply(lambda s: (s >= 0).any()).mean()
    assert 0.2 < dirty < 0.45       # ~30% target (multi-day drift and event spill-over add a little)


def test_no_event_overlap():
    out, ev = I.inject_series(synth(120, 5), seed=5)
    ev = ev.sort_values("start")
    assert (ev.start.iloc[1:].to_numpy() > ev.end.iloc[:-1].to_numpy()).all()


def test_real_gaps_stay_nan():
    df = synth(30, 15); df.loc[100:110, "glucose_mgdl"] = np.nan; df.loc[100:110, "is_gap"] = True
    out, _ = I.inject_series(df, seed=6)
    assert out.glucose_obs[100:111].isna().all()


def test_specific_semantics():
    df = synth(60, 5)
    o, e = I.inject_series(df, seed=7, types=["frozen"]); r = e.iloc[0]
    seg = o[(o.timestamp >= r.start) & (o.timestamp <= r.end)].glucose_obs
    assert seg.nunique() == 1 and 30 <= (r.end - r.start).total_seconds() / 60 + 5 <= 185
    o, e = I.inject_series(df, seed=7, types=["dropout"]); r = e.iloc[0]
    assert o[(o.timestamp >= r.start) & (o.timestamp <= r.end)].glucose_obs.isna().all()
    o, e = I.inject_series(df, seed=7, types=["delay"]); r = e.iloc[0]
    import json; k = int(json.loads(r.parameters)["shift_min"]) // 5
    i = o.index[o.timestamp == r.start][0]
    assert o.glucose_obs[i] == df.glucose_mgdl[i - k]
    o, e = I.inject_series(df, seed=7, types=["hypo_masking_naive"]); r = e.iloc[0]
    seg = o[(o.timestamp >= r.start) & (o.timestamp <= r.end)]
    assert seg.glucose_mgdl.min() < 70 and seg.glucose_obs.min() >= 85 - 1e-9
    assert (seg.glucose_obs == seg.glucose_obs.min()).sum() >= 2                 # naive version: a plateau of identical readings
    o, e = I.inject_series(df, seed=7, types=["hypo_masking"]); r = e.iloc[0]
    seg = o[(o.timestamp >= r.start) & (o.timestamp <= r.end)]
    assert seg.glucose_mgdl.min() < 70 and seg.glucose_obs.min() >= 85 - 1e-6   # raised out of the low range
    shift = (seg.glucose_obs - seg.glucose_mgdl).to_numpy()
    assert shift.min() >= -1e-9 and shift.max() > 5                              # raised, never lowered
    core = np.flatnonzero(shift >= shift.max() - 1e-9)
    assert len(core) >= 1 and np.abs(np.diff(seg.glucose_obs.to_numpy()[core])).max() > 0 or len(core) < 3   # the natural wiggle is kept (no plateau)
    assert np.abs(np.diff(shift)).max() < 8 * 5 / 3                              # the shift is ramped in/out, no cliff
    o, e = I.inject_series(df, seed=7, types=["bias"]); r = e.iloc[0]
    d = (o.glucose_obs - o.glucose_mgdl)[o.event_id == r.event_id]
    assert np.isclose(abs(d.median()), (10, 20, 40), atol=1e-6).any()


# ---- PISA
def test_pisa_curve_peak_and_shape():
    P, D, tau = 30.0, 40.0, 10.0
    t = np.arange(0, 400, 1.0); x = I.pisa_curve(t, P, D, tau)
    assert x.max() <= 0 and np.isclose(x.min(), -P * (1 - np.exp(-D / tau)), atol=1e-6)
    assert t[x.argmin()] == D and abs(x[-1]) < 1e-3            # recovers
    assert np.abs(np.diff(x)).max() < P / tau + 1e-9           # no cliff: first-order filter slope bound


def test_pisa_draws_match_reported_medians():
    rng = np.random.default_rng(0)
    d = pd.DataFrame([I.draw_pisa(rng) for _ in range(20000)])
    ref = C.PISA["reference_observed"]
    assert 20 < d.P.median() < 28 and 20 < d.D.median() < 28   # exp(3.17)=23.8, exp(3.19)=24.3
    assert 8 < d.tau.median() < 12                             # gamma(2.35,4.81) median ~ 9.5-10
    assert abs(d.A.median() - ref["A_median"]) < 8
    c = d[["P", "D", "tau"]].corr()
    assert c.loc["P", "tau"] < -0.3 and c.loc["P", "D"] > 0.05


def test_pisa_drops_can_trigger_baysal_rate_rules():
    """Realised drop rate (per minute, on the series' own grid) must reach the -1.9..-3.1 mg/dL/min rules."""
    rng = np.random.default_rng(1)
    d = [I.draw_pisa(rng) for _ in range(3000)]
    for step in (5, 15):
        t = np.arange(0, 120, step)
        rates = np.array([np.diff(I.pisa_curve(t, p["P"], p["D"], p["tau"])).min() / step for p in d])
        frac = (rates <= C.BAYSAL_RATE_RANGE[1]).mean()
        print(f"step {step}: fraction of PISA events with a drop faster than -1.9/min = {frac:.2f}")
        if step == 5:
            assert frac > 0.15


def test_pisa_sensitivity_scales():
    base = np.random.default_rng(2); a = I.draw_pisa(base)
    C.PISA["tau_scale"] = 2.0
    try:
        b = I.draw_pisa(np.random.default_rng(2))
    finally:
        C.PISA["tau_scale"] = 1.0
    assert np.isclose(b["tau"], 2 * a["tau"]) and np.isclose(a["P"], b["P"])


def test_pisa_mostly_at_night():
    hrs = []
    for s in range(30):
        _, e = I.inject_series(synth(30, 5, pid=f"p{s}"), seed=9, types=["pisa"])
        hrs += list(pd.DatetimeIndex(e.start).hour)
    night = np.mean(np.array(hrs) < 8)
    assert night > 0.6


# ---- upward share, fallback ranges, Poisson frequency
def test_upward_artifacts_share_and_sign():
    rng = np.random.default_rng(0)
    d = [I.draw_pisa(rng) for _ in range(4000)]
    share = np.mean([x["direction"] == "up" for x in d])
    assert 0.05 < share < 0.10
    ups = 0
    for s in range(40):
        o, e = I.inject_series(synth(30, 5, pid=f"u{s}"), seed=11, types=["pisa"])
        for r in e.itertuples():
            dev = (o.glucose_obs - o.glucose_mgdl)[o.event_id == r.event_id]
            up = json.loads(r.parameters)["direction"] == "up"
            ups += up
            assert (dev.max() > 1 and dev.min() > -1e-6) if up else (dev.min() < -1 and dev.max() < 1e-6)
    assert ups > 0


def test_fallback_ranges_and_sources():
    old = C.PISA["param_source_mode"]; C.PISA["param_source_mode"] = "fallback_ranges"
    try:
        rng = np.random.default_rng(1); d = pd.DataFrame([I.draw_pisa(rng) for _ in range(3000)])
    finally:
        C.PISA["param_source_mode"] = old
    assert d.A.between(20, 40).all() and d.D.between(15, 90).all()
    assert (3 * d.tau).between(15, 30).all()                       # recovery 15-30 min
    assert np.allclose(d.P * (1 - np.exp(-d.D / d.tau)), d.A)
    assert set(d.param_source) == {"ranges_Mensh_Baysal_Manzoni_Idi"}
    assert all({"depth_A_mgdl", "duration_D_min", "recovery_min"} == set(v) for v in d.value_sources)


def test_poisson_frequency_mode():
    old = C.PISA["frequency_mode"]; C.PISA["frequency_mode"] = "poisson"
    try:
        n = 0; days = 0
        for s in range(20):
            df = synth(40, 5, pid=f"q{s}")
            o, e = I.inject_series(df, seed=13, types=["pisa", "bias"])
            n += (e.type == "pisa").sum(); days += 40
    finally:
        C.PISA["frequency_mode"] = old
    assert 0.12 < n / days < 0.28                                # ~0.2 events/day (some dropped when no free spot)


def test_injected_values_have_the_sensor_resolution():
    """Injected readings must be whole mg/dL (or multiples of 1.8) like the clean data; decimals would let a detector cheat."""
    import numpy as np
    from src import inject as I
    assert I.native_resolution(np.array([100.0, 101.0, 99.0, np.nan])) == 1.0
    assert I.native_resolution(np.array([5.5 * 18, 6.1 * 18, 7.0 * 18])) == 1.8
    assert I.native_resolution(np.array([100.3, 101.7, 99.1])) == 0.0
    o = I.quantise_to_sensor(np.array([100.4, 120.6, np.nan]), np.array([100.0, 120.0, 110.0]))
    assert o[0] == 100.0 and o[1] == 121.0 and np.isnan(o[2])
