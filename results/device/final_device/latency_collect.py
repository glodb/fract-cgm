"""Step 5 latency method (same as scripts/device_latency.py: cycle counter on the board, golden windows read from flash, no serial I/O inside the timed region,
20 warm-up windows, 5 full passes over the 9,696 golden windows), for the escalation firmware. Writes ONLY into results/device/final_device/.
  python latency_collect.py <tag> <repeat> <cpu_mhz>
Line format from the board: b pass golden_id step_min row tick_cycles forecaster_cycles invoke_cycles total_timer_us esc_cycles sent
Also records the board's own H (heap, arena, main stack) and BH (benchmark task stack) lines."""
import sys, os, time, pandas as pd, serial
O = "results/device/final_device"; tag, rep, MHZ = sys.argv[1], sys.argv[2], int(sys.argv[3])
COLS = ["pass", "golden_id", "step_min", "row", "tick_cycles", "forecaster_cycles", "invoke_cycles", "total_timer_us", "esc_cycles", "sent"]
RAW = f"{O}/raw/raw_{tag}_rep{rep}.csv"; assert not os.path.exists(RAW); os.makedirs(f"{O}/raw", exist_ok=True)
s = serial.Serial(); s.port = "/dev/ttyACM0"; s.baudrate = 115200; s.timeout = 0.2; s.dtr = False; s.rts = False; s.open(); time.sleep(1.5); s.reset_input_buffer()
lg = open(f"{O}/raw/serial_{tag}_rep{rep}.txt", "ab"); extra = open(f"{O}/raw/heap_stack_{tag}_rep{rep}.txt", "w")
def until(stop, timeout):
    buf = b""; t0 = time.time(); out = []
    while time.time() - t0 < timeout:
        d = s.read(65536)
        if d: lg.write(d); buf += d
        while b"\n" in buf:
            ln, buf = buf.split(b"\n", 1); ln = ln.decode(errors="replace").strip(); out.append(ln)
            if ln.startswith(stop): return out
            if ln.startswith("=== FRACT"): return None
    return None
def ask_h(label):
    s.write(b"H\n"); r = until("H ", 10); extra.write(f"# {label}\n" + "\n".join(l for l in (r or []) if l.startswith("H ")) + "\n"); extra.flush()
ask_h("before the benchmark passes")
for p in range(5):
    s.write(b"B %d\n" % p); r = until("BD", 400)
    if r is None: sys.exit(f"pass {p} incomplete: discarded")
    bi = [l for l in r if l.startswith("BI")]; hz = int(bi[0].split("cpu_hz=")[1].split()[0]); assert hz == MHZ * 1_000_000, hz
    for l in r:
        if l.startswith("BH"): extra.write(f"# pass {p}\n{l}\n")
    rows = [list(map(int, l.split()[1:])) for l in r if l.startswith("b ")]; assert len(rows[0]) == 10; df = pd.DataFrame(rows, columns=COLS); assert len(df) == 9696
    df.to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False); print(f"{tag} rep{rep} pass {p}: {len(df)}", flush=True)
ask_h("after the 5 benchmark passes"); extra.close()
