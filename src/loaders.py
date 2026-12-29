"""Raw-file loaders. Each returns a long DataFrame (COLUMNS in common.py) before the coverage filter."""
from __future__ import annotations
import glob, os
import numpy as np
import pandas as pd
from .common import COLUMNS, MMOL_TO_MGDL, to_native_grid


def _frame(dataset, pid, device, grid, sampling, unit="mg/dL"):
    grid = grid.copy()
    grid["dataset"], grid["patient_id"], grid["device"] = dataset, str(pid), device
    grid["sampling_min"], grid["orig_unit"] = sampling, unit
    return grid[COLUMNS]


def load_shanghai(root: str, log: list[dict]) -> pd.DataFrame:
    """ShanghaiT1DM/T2DM: one Excel file per recording segment, 15-min CGM in mg/dL.

    Segments of the same patient are kept as separate grids (weeks may lie between them);
    patient_id = file prefix (1xxx = T1DM, 2xxx = T2DM).
    """
    parts = []
    for f in sorted(glob.glob(os.path.join(root, "Shanghai_T*DM", "[12]*.xls*"))):
        name = os.path.basename(f)  # skips Excel lock files "~$..."
        x = pd.read_excel(f)
        cgm_col = [c for c in x.columns if str(c).strip().startswith("CGM")][0]
        ts = pd.to_datetime(x["Date"], errors="coerce")
        n_bad_ts = int(ts.isna().sum())
        if n_bad_ts:
            log.append(dict(dataset="shanghai_t2dm" if name[0]=="2" else "shanghai_t1dm", patient_id=name.split("_")[0], device="CGM", day="",
                            reason=f"{n_bad_ts} rows without timestamp dropped in {name}"))
        g = pd.to_numeric(x[cgm_col], errors="coerce")
        grid = to_native_grid(ts, g, 15)
        if grid.empty:
            continue
        pid = name.split("_")[0]
        fr = _frame("shanghai_t1dm" if pid.startswith("1") else "shanghai_t2dm", pid, "CGM", grid, 15)
        parts.append(fr)
    return pd.concat(parts, ignore_index=True)




def load_cgmacros(root: str, log: list[dict]) -> pd.DataFrame:
    """CGMacros: per-minute CSV where the Libre (15-min) and Dexcom (5-min) columns are
    linearly interpolated copies of the native readings. We keep only the native
    samples (never the interpolated minutes) and label the device."""
    parts = []
    for d in sorted(glob.glob(os.path.join(root, "CGMacros-*"))):
        pid = os.path.basename(d).split("-")[1]
        x = pd.read_csv(os.path.join(d, os.path.basename(d) + ".csv"), parse_dates=["Timestamp"])
        t = ((x.Timestamp - x.Timestamp.iloc[0]).dt.total_seconds() / 60).round().astype(int).to_numpy()
        for col, dev, step in (("Libre GL", "Libre", 15), ("Dexcom GL", "Dexcom", 5)):
            s = x[col].to_numpy(dtype=float)
            have = ~np.isnan(s)
            if have.sum() < 3:
                continue
            # phase: native samples are the "knots" where slope changes; find the dominant t % step
            k = np.where(have[1:-1] & have[:-2] & have[2:])[0] + 1
            knots = k[np.abs(s[k + 1] - 2 * s[k] + s[k - 1]) > 1e-6]
            phase = int(pd.Series(t[knots] % step).mode().iloc[0]) if len(knots) else int(t[have][0] % step)
            native = have & (t % step == phase)
            grid = to_native_grid(x.Timestamp[native], pd.Series(s[native]), step)
            parts.append(_frame("cgmacros", pid, dev, grid, step))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- MetaboNet
MB_COLS = ["id", "date", "CGM", "cgm_device", "source_file"]


def spool_metabonet(parquet_path: str, interim_dir: str) -> list[str]:
    """Stream the 155M-row parquet once and keep only rows with a CGM value, one file per
    source study (columns: id, date, CGM, cgm_device). Returns the source names."""
    import pyarrow as pa, pyarrow.parquet as pq
    os.makedirs(interim_dir, exist_ok=True)
    f = pq.ParquetFile(parquet_path)
    writers, schema = {}, None
    try:
        for i in range(f.num_row_groups):
            t = f.read_row_group(i, columns=MB_COLS).to_pandas()
            t = t[t.CGM.notna()]
            for src, g in t.groupby("source_file", observed=True):
                tab = pa.Table.from_pandas(g.drop(columns="source_file").astype(
                    {"id": "string", "cgm_device": "string"}), preserve_index=False)
                if src not in writers:
                    writers[src] = pq.ParquetWriter(os.path.join(interim_dir, f"metabonet_{src}.parquet"), tab.schema)
                writers[src].write_table(tab)
    finally:
        for w in writers.values():
            w.close()
    return sorted(writers)


def modal_step_min(ts: pd.Series) -> float:
    d = ts.diff().dt.total_seconds().div(60).round()
    d = d[d > 0]
    return float(d.mode().iloc[0]) if len(d) else float("nan")


def iter_metabonet_source(path: str, src: str, log: list[dict]):
    """Yield one unfiltered frame per (patient, device) of a MetaboNet source study.
    CGM is already mg/dL (range 20-500 in every source). patient_id = '<source>_<id>' because ids are
    only unique within a source. Sampling rate = modal timestamp step; only 5 or 15 min is accepted."""
    import pyarrow.parquet as pq
    x = pq.read_table(path, read_dictionary=["id", "cgm_device"]).to_pandas()
    x["id"] = x["id"].astype("category"); x["cgm_device"] = x["cgm_device"].astype("category")
    for (pid, dev), g in x.groupby(["id", "cgm_device"], sort=False, observed=True):
        step = modal_step_min(g.date.sort_values())
        label = f"{src}_{pid}"
        if step not in (5, 15):
            log.append(dict(dataset="metabonet", patient_id=label, device=str(dev), day="",
                            reason=f"patient-device dropped: modal sampling step {step} min is not 5 or 15"))
            continue
        yield _frame("metabonet", label, str(dev), to_native_grid(g.date, g.CGM, int(step)), int(step))
