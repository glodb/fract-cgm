import numpy as np, pandas as pd
from src import splits as S


def fake_days():
    rows = []
    def add(ds, src, pid, dev, n, start="2024-01-01", step=5):
        for d in pd.date_range(start, periods=n):
            rows.append(dict(dataset=ds, source=src, patient_id=pid, device=dev, day=d, n_readings=250,
                             sampling_min=step, coverage=0.9))
    for i in range(30): add("metabonet", "A", f"A_{i}", "x", 40)
    for i in range(10): add("metabonet", "B", f"B_{i}", "x", 25)
    add("metabonet", "C", "C_1", "x", 3)                          # too short for split 1
    for i in range(10):                                            # two devices, same person
        add("cgmacros", "cgmacros", f"{i:03d}", "Dexcom", 12); add("cgmacros", "cgmacros", f"{i:03d}", "Libre", 12, step=15)
    for i in range(10): add("shanghai_t2dm", "shanghai_t2dm", f"2{i:03d}", "CGM", 10, step=15)
    return pd.DataFrame(rows)


def test_no_leakage_and_all_protocols():
    d = fake_days(); a = S.build_assignments(d, seeds=(0, 1)); S.check_no_leakage(a)


def test_split1_chronological_with_buffer_and_shared_devices():
    d = fake_days(); s = S.split_same_patients_new_days(d)
    g = d.assign(s=s)
    p = g[g.patient_id == "A_0"].sort_values("day")
    # 40 days: train 0-23, val 24-31, test 32-39; boundary days 23/24 and 31/32 dropped
    assert list(p.s.iloc[[0, 22, 23, 24, 25, 30, 31, 32, 33, 39]]) == ["train", "train", "", "", "val", "val", "", "", "test", "test"]
    assert (p.s == "").sum() >= 2                                  # buffer days around both boundaries
    assert (g[g.patient_id == "C_1"].s == "").all()                # < 7 days -> excluded
    c = g[g.dataset == "cgmacros"]                                 # both devices of a person: identical day labels
    for pid, q in c.groupby("patient_id"):
        a = q[q.device == "Dexcom"].set_index("day").s; b = q[q.device == "Libre"].set_index("day").s
        assert a.equals(b)


def test_split2_stratified_and_reproducible():
    d = fake_days()
    a = S.split_unseen_patients(d, 0); b = S.split_unseen_patients(d, 0); c = S.split_unseen_patients(d, 1)
    assert a.equals(b) and not a.equals(c)
    for src in ("A", "B"):
        r = a[d.source == src]
        assert {"train", "val", "test"} <= set(r)
    assert (d.assign(s=a).groupby("patient_id").s.nunique() == 1).all()


def test_split3_test_dataset_never_in_train():
    d = fake_days(); s = S.split_unseen_dataset(d, "shanghai_t2dm")
    g = d.assign(s=s)
    assert (g[g.dataset == "shanghai_t2dm"].s == "test").all()
    assert set(g[g.dataset == "metabonet"].s) <= {"train", "val"}
    assert (g[g.dataset == "cgmacros"].s == "").all()


def test_poisoning_eligible():
    e = S.poisoning_eligible(fake_days())
    assert set(e.patient_id) == {f"A_{i}" for i in range(30)} | {f"B_{i}" for i in range(10)}
