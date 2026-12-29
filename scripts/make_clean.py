"""Step 1: raw -> data/clean/{shanghai_*,cgmacros,metabonet}.parquet + removed_log.csv + summary.md.
Run scripts/spool_metabonet.py first (creates data/interim/)."""
import glob, os, sys
sys.path.insert(0, ".")
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from src.common import COLUMNS, coverage_filter
from src.loaders import load_shanghai, load_cgmacros, iter_metabonet_source
from src.summary import Accum, write_summary

OUT = "data/clean"
os.makedirs(OUT, exist_ok=True)
log, acc = [], Accum()


def write(name, frames):
    """Coverage-filter each patient frame, accumulate stats, stream to one parquet file."""
    w, n = None, 0
    for fr in frames:
        fr = coverage_filter(fr.sort_values("timestamp", kind="stable").reset_index(drop=True), log)
        if fr.empty:
            continue
        acc.add(fr)
        t = pa.Table.from_pandas(fr[COLUMNS].astype({"dataset": "string", "patient_id": "string", "device": "string"}),
                                 preserve_index=False)
        if w is None:
            w = pq.ParquetWriter(os.path.join(OUT, f"{name}.parquet"), t.schema)
        w.write_table(t); n += len(t)
    if w:
        w.close()
    print(name, n, "rows", flush=True)


def by_patient(df):
    for _, g in df.groupby(["dataset", "patient_id", "device"], sort=True):
        yield g.reset_index(drop=True)


write("shanghai", by_patient(load_shanghai("data/raw/shanghai", log)))
write("cgmacros", by_patient(load_cgmacros("data/raw/cgmacros", log)))


# MetaboNet re-packages Shanghai T1DM, which we also load from its own raw files: keep it only once
# (as the standalone Shanghai dataset) so "train MetaboNet, test Shanghai" cannot leak.
EXCLUDE_SOURCES = {"ShanghaiT1DM": "source excluded from metabonet: duplicate of data/raw/shanghai (ShanghaiT1DM); avoids train/test leakage"}


def mb():
    for p in sorted(glob.glob("data/interim/metabonet_*.parquet")):
        src = os.path.basename(p)[len("metabonet_"):-len(".parquet")]
        if src in EXCLUDE_SOURCES:
            log.append(dict(dataset="metabonet", patient_id=f"{src}_*", device="", day="", reason=EXCLUDE_SOURCES[src]))
            print("  skipping", src, flush=True)
            continue
        print("  source", src, flush=True)
        yield from iter_metabonet_source(p, src, log)


write("metabonet", mb())
pd.DataFrame(log).to_csv(os.path.join(OUT, "removed_log.csv"), index=False)
write_summary(acc, pd.DataFrame(log), os.path.join(OUT, "summary.md"))
