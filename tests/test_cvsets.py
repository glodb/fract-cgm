import numpy as np, pandas as pd
from src import cvsets as C, protocol as PR


def fake_assign():
    rows = []
    for src in ("A", "B", "C"):
        for i in range(60):
            role = "train" if i < 40 else ("val" if i < 50 else "test")
            rows.append(dict(dataset="metabonet", source=src, patient_id=f"{src}{i}", **{PR.SPLIT: role}))
    return pd.DataFrame(rows)


def test_every_pool_person_is_tested_once_and_never_trained_on_in_its_fold():
    t = C.build_table(fake_assign())
    assert t.patient_id.is_unique and set(t.fold) == set(range(5))
    assert (t[t.fold == 0].role0 == "test").all()
    for k in range(5):
        tr, va, te = C.split(t, k)
        s_tr, s_va, s_te = set(tr.patient_id), set(va.patient_id), set(te.patient_id)
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)
        assert s_tr | s_va | s_te == set(t.patient_id)
        assert len(te) == 24 and va.groupby("source").size().max() <= 8
    assert sorted(set().union(*[set(C.split(t, k)[2].patient_id) for k in range(5)])) == sorted(t.patient_id)


def test_fold0_is_the_single_split_protocol():
    t = C.build_table(fake_assign()); tr, va, te = C.split(t, 0)
    assert len(tr) == 3 * 24 and len(va) == 3 * 8 and len(te) == 3 * 8


def test_downsample_keeps_real_readings_and_only_5_min_series():
    n = 30; ts = np.datetime64("2024-01-01T00:00") + np.arange(n) * np.timedelta64(5, "m")
    s = pd.DataFrame(dict(timestamp=ts, glucose_mgdl=np.arange(n, dtype=float), sampling_min=5, device="Dexcom", is_gap=False))
    d = C.downsample([s, s.assign(sampling_min=15)])
    assert len(d) == 1 and (d[0].sampling_min == 15).all() and d[0].glucose_mgdl.tolist() == list(range(0, 30, 3))
    assert (d[0].timestamp.diff().dropna() == pd.Timedelta(minutes=15)).all() and C.rate_group(d[0]) == "ds15" and C.rate_group(s) == "5"
