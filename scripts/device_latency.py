"""Device plan Step 5 (main venv): latency per window. The board times (cycle counter, 1 cycle resolution; esp_timer as a cross-check) each golden window with the data
stored in flash and NO serial I/O inside the timed region; the host only collects the numbers AFTER each pass. One unit = one full pass over the golden set; a pass
that is cut short is discarded, never averaged in. Resumable (results/device/latency_progress_<f>MHz.json).
  python scripts/device_latency.py --mhz 240 --passes 5       collect
  python scripts/device_latency.py --summarise                 rebuild results/device/latency_summary.csv from the raw CSVs (no board)
Parts per window: features+rules (tick minus forecaster, includes scaling and int8 quantisation), forecaster (only windows where a forecast was possible),
model Invoke() (includes copying the 27 inputs), total = tick + Invoke."""
import sys, os, time, json, glob, argparse
import numpy as np, pandas as pd
D = "results/device"; ap = argparse.ArgumentParser(); ap.add_argument("--mhz", type=int); ap.add_argument("--passes", type=int, default=5); ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--summarise", action="store_true"); a = ap.parse_args()
COLS = ["pass", "golden_id", "step_min", "row", "tick_cycles", "forecaster_cycles", "invoke_cycles", "total_timer_us"]
def summarise():
    rows = []
    for f in sorted(glob.glob(f"{D}/latency_raw_*MHz.csv")):
        mhz = int(os.path.basename(f).split("_")[2].replace("MHz.csv", "")); d = pd.read_csv(f); hz = mhz * 1e6; us = lambda c: c / hz * 1e6
        d["features_rules_us"] = us(d.tick_cycles - d.forecaster_cycles); d["forecaster_us"] = np.where(d.forecaster_cycles > 0, us(d.forecaster_cycles), np.nan); d["invoke_us"] = us(d.invoke_cycles); d["total_us"] = us(d.tick_cycles + d.invoke_cycles)
        d["timer_total_us"] = d.total_timer_us.astype(float)
        for grp, g in [("all", d), ("5 min", d[d.step_min == 5]), ("15 min", d[d.step_min == 15])]:
            for part in ["features_rules_us", "forecaster_us", "invoke_us", "total_us", "timer_total_us"]:
                v = g[part].dropna().to_numpy()
                if len(v): rows.append(dict(cpu_mhz=mhz, sampling=grp, part=part.replace("_us", ""), count=len(v), windows=g[["golden_id", "row"]].drop_duplicates().shape[0], passes=g["pass"].nunique(), median_us=np.median(v), p95_us=np.percentile(v, 95), max_us=v.max(), mean_us=v.mean(), min_us=v.min(),
                                           method="cycle counter (esp_cpu_get_cycle_count) / measured cpu_hz" if part != "timer_total_us" else "esp_timer_get_time (1 us resolution)"))
    s = pd.DataFrame(rows); s.to_csv(f"{D}/latency_summary.csv", index=False); print(s.round(2).to_string(index=False)); return s
if a.summarise: summarise(); sys.exit(0)
import serial
RAW, PRG, LOG = f"{D}/latency_raw_{a.mhz}MHz.csv", f"{D}/latency_progress_{a.mhz}MHz.json", f"{D}/latency_serial_{a.mhz}MHz.log"
prog = json.load(open(PRG)) if os.path.exists(PRG) else {"done": []}
s = serial.Serial(); s.port = a.port; s.baudrate = 115200; s.timeout = 0.2; s.dtr = False; s.rts = False; s.open(); lg = open(LOG, "ab"); time.sleep(1); s.reset_input_buffer()
def readlines_until(stop, timeout):
    buf = b""; t0 = time.time(); out = []
    while time.time() - t0 < timeout:
        d = s.read(65536)
        if d: lg.write(d); buf += d
        while b"\n" in buf:
            ln, buf = buf.split(b"\n", 1); ln = ln.decode(errors="replace").strip(); out.append(ln)
            if ln.startswith(stop): return out
            if ln.startswith("=== FRACT"): return None
    return None
for p in range(a.passes):
    if p in prog["done"]: continue
    s.write(b"B %d\n" % p); r = readlines_until("BD", 300)
    if r is None: print(f"pass {p} incomplete (timeout or board reset): discarded, rerun to redo it"); sys.exit(1)
    bi = [l for l in r if l.startswith("BI")]; hz = int(bi[0].split("cpu_hz=")[1].split()[0])
    if hz != a.mhz * 1_000_000: sys.exit(f"board runs at {hz} Hz, expected {a.mhz} MHz")
    rows = [list(map(int, l.split()[1:])) for l in r if l.startswith("b ")]; df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False); prog["done"].append(p); json.dump(prog, open(PRG, "w")); print(f"pass {p}: {len(df)} windows at {a.mhz} MHz")
print("collected", a.mhz, "MHz passes done:", sorted(prog["done"]))
