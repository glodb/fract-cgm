import numpy as np, pandas as pd
from src.common import to_native_grid, coverage_filter


def ts(minutes, start="2024-01-01"):
    return pd.Series(pd.Timestamp(start) + pd.to_timedelta(minutes, unit="m"))


def test_gap_rows_inserted_not_interpolated():
    t = ts([0, 15, 60, 75]); g = pd.Series([100., 110., 120., 130.])
    out = to_native_grid(t, g, 15)
    assert len(out) == 6 and out.is_gap.sum() == 2
    assert out.glucose_mgdl[out.is_gap].isna().all()
    assert list(out.glucose_mgdl.dropna()) == [100., 110., 120., 130.]


def test_long_hole_is_a_break_not_filled():
    out = to_native_grid(ts([0, 15, 15 + 24 * 60]), pd.Series([1., 2., 3.]), 15)
    assert len(out) == 3


def test_real_timestamps_kept_and_sorted():
    out = to_native_grid(ts([30, 0, 15]), pd.Series([3., 1., 2.]), 15)
    assert list(out.glucose_mgdl) == [1., 2., 3.] and out.timestamp.is_monotonic_increasing


def _frame(n_present, step=15):
    n = 1440 // step
    t = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) * step, unit="m")
    g = np.where(np.arange(n) < n_present, 100.0, np.nan)
    return pd.DataFrame(dict(dataset="d", patient_id="p", device="x", timestamp=t, glucose_mgdl=g,
                             sampling_min=step, is_gap=np.isnan(g)))


def test_coverage_filter_70pct():
    log = []
    assert len(coverage_filter(_frame(68), log)) == 96 and not log      # 70.8% kept
    out = coverage_filter(_frame(67), log)                               # 69.8% removed
    assert out.empty and len(log) == 1 and "coverage" in log[0]["reason"]
