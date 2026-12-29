"""Pass 1: split the big MetaboNet parquet into per-source CGM-only files in data/interim/."""
import sys, time
sys.path.insert(0, ".")
from src.loaders import spool_metabonet
t = time.time()
print(spool_metabonet("data/raw/metabonet/metabonet_public.parquet", "data/interim"), f"{time.time()-t:.0f}s")
