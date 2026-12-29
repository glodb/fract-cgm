"""Builds memory_with_escalation.md/.csv from the idf.py size outputs in memory_raw/ (new builds) and results/device/memory_raw/ (old Step 6 builds). Flash and static RAM only, as in results/device/memory.md."""
import re, os, json, pandas as pd
O = "results/device/escalation_on_board"; OLD = "results/device/memory_raw"
def parse(path):
    t = open(path, errors="replace").read(); d = {}; sec = None
    for ln in t.splitlines():
        m = re.match(r"[│|]\s*(\.?[A-Za-z0-9 _/]+?)\s*[│|]\s*(\d+)\s*[│|]", ln)
        if not m: continue
        name, val = m.group(1).strip(), int(m.group(2))
        if not name.startswith("."): sec = name
        else: d[f"{sec} {name}"] = val
    b = re.search(r"binary size (0x[0-9a-f]+) bytes", t); d["image"] = int(b.group(1), 16) if b else None; return d
rows = {}
for lab, p in (("baseline (old)", f"{OLD}/size_baseline.txt"), ("stage 1 16 KB arena (old, Step 6)", f"{OLD}/size_stage1.txt"), ("stage 1 2 KB arena (old, Step 6)", f"{OLD}/size_stage1_arena2048.txt"),
               ("baseline (rebuilt in new folder)", f"{O}/memory_raw/size_baseline.txt"), ("stage 1 16 KB, control (escalation compiled out)", f"{O}/memory_raw/size_stage1_ctrl.txt"), ("stage 1 16 KB, WITH escalation", f"{O}/memory_raw/size_stage1_esc.txt"),
               ("stage 1 2 KB, control", f"{O}/memory_raw/size_s2048_ctrl.txt"), ("stage 1 2 KB, WITH escalation", f"{O}/memory_raw/size_s2048_esc.txt"), ("full test firmware, control", f"{O}/memory_raw/size_full_ctrl.txt"), ("full test firmware, WITH escalation", f"{O}/memory_raw/size_full_esc.txt")):
    rows[lab] = parse(p)
D = pd.DataFrame(rows).T[["image", "Flash Code .text", "Flash Data .rodata", "IRAM .text", "DIRAM .text", "DIRAM .data", "DIRAM .bss"]]; D["static RAM (.data+.bss)"] = D["DIRAM .data"] + D["DIRAM .bss"]; D.to_csv(f"{O}/memory_with_escalation.csv"); print(D.to_string())
