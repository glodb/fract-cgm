"""Latency per golden window WITH the escalation step, same method as scripts/device_latency.py (cycle counter, data from flash, no serial I/O in the timed region, 20 warm-up windows,
5 full passes). New columns: esc_cycles (ring-buffer update + level compare + payload assembly when the window is escalated; NOT the USB/BLE transfer) and sent (1 if the board escalated).
  python latency_escalation.py collect <tag>     tag = esc (escalation firmware) or ctrl (same code, escalation compiled out)
  python latency_escalation.py summarise         writes latency_with_escalation.csv / .md beside the old values from results/device/latency_summary.csv"""
import sys, os, time, json, numpy as np, pandas as pd
O = "results/device/escalation_on_board"; MHZ = 240; HZ = MHZ * 1e6
COLS = ["pass", "golden_id", "step_min", "row", "tick_cycles", "forecaster_cycles", "invoke_cycles", "total_timer_us", "esc_cycles", "sent"]
if sys.argv[1] == "collect":
    import serial; tag = sys.argv[2]; RAW = f"{O}/latency_raw_{MHZ}MHz_{tag}.csv"; assert not os.path.exists(RAW), "refusing to append to an existing raw file"
    s = serial.Serial(); s.port = "/dev/ttyACM0"; s.baudrate = 115200; s.timeout = 0.2; s.dtr = False; s.rts = False; s.open(); lg = open(f"{O}/latency_serial_{MHZ}MHz_{tag}.log", "ab"); time.sleep(1); s.reset_input_buffer()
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
    for p in range(5):
        s.write(b"B %d\n" % p); r = until("BD", 300)
        if r is None: sys.exit(f"pass {p} incomplete: discarded")
        bi = [l for l in r if l.startswith("BI")]; hz = int(bi[0].split("cpu_hz=")[1].split()[0]); assert hz == MHZ * 1_000_000, hz
        rows = [list(map(int, l.split()[1:])) for l in r if l.startswith("b ")]; df = pd.DataFrame(rows, columns=COLS); assert len(df) == 9696, len(df)
        df.to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False); print(f"pass {p}: {len(df)} windows", flush=True)
        hs = [l for l in r if l.startswith("BH")]; open(f"{O}/latency_serial_{MHZ}MHz_{tag}_stackhw.txt", "a").write("\n".join(hs) + "\n")
else:
    us = lambda c: c / HZ * 1e6; rows = []
    old = pd.read_csv("results/device/latency_summary.csv"); old = old[old.cpu_mhz == MHZ]
    for tag in ("esc", "ctrl"):
        d = pd.read_csv(f"{O}/latency_raw_{MHZ}MHz_{tag}.csv")
        d["features_rules"] = us(d.tick_cycles - d.forecaster_cycles); d["forecaster"] = np.where(d.forecaster_cycles > 0, us(d.forecaster_cycles), np.nan); d["model_invoke"] = us(d.invoke_cycles)
        d["total_old_definition"] = us(d.tick_cycles + d.invoke_cycles); d["escalation_step_all_windows"] = us(d.esc_cycles); d["escalation_step_sent_windows"] = np.where(d.sent == 1, us(d.esc_cycles), np.nan)
        d["total_with_escalation"] = us(d.tick_cycles + d.invoke_cycles + d.esc_cycles); d["timer_total_us"] = d.total_timer_us.astype(float)
        for grp, g in (("all", d), ("5 min", d[d.step_min == 5]), ("15 min", d[d.step_min == 15])):
            for part in ("features_rules", "forecaster", "model_invoke", "total_old_definition", "escalation_step_all_windows", "escalation_step_sent_windows", "total_with_escalation", "timer_total_us"):
                v = g[part].dropna().to_numpy()
                if len(v): rows.append(dict(build=tag, sampling=grp, part=part, count=len(v), median_us=np.median(v), p95_us=np.percentile(v, 95), max_us=v.max(), mean_us=v.mean()))
    S = pd.DataFrame(rows); S.to_csv(f"{O}/latency_with_escalation.csv", index=False)
    om = {(r.sampling, r.part): r for r in old.itertuples()}
    L = ["# Latency with the escalation step (240 MHz), beside the old values", "", "Same board, same method as `results/device/latency.md` (cycle counter, 9,696 golden windows from flash, 20 warm-up windows, 5 full passes = 48,480 timings per build, no serial I/O in the timed region). All values in microseconds.",
         "`escalation firmware` = this test (new folder `firmware_escalation/`); `control` = the same new source tree built with the escalation compiled out (`-D S1_ESC=0`), measured on the same day; `old (Step 5)` = `results/device/latency_summary.csv`, 240 MHz. Timer totals include the escalation step in the escalation build.", "",
         "| sampling | part | old (Step 5) median / p95 / max | control median / p95 / max | **escalation firmware median / p95 / max** |", "|---|---|---|---|---|"]
    gget = lambda tag, grp, part: S[(S.build == tag) & (S.sampling == grp) & (S.part == part)]
    f3 = lambda r: f"{r.median_us:.2f} / {r.p95_us:.2f} / {r.max_us:.2f}"
    pmap = [("features + rules", "features_rules", "features_rules"), ("forecaster", "forecaster", "forecaster"), ("model Invoke", "model_invoke", "invoke"), ("total, old definition (tick + Invoke)", "total_old_definition", "total"),
            ("escalation step, all windows", "escalation_step_all_windows", None), ("escalation step, sent windows only", "escalation_step_sent_windows", None), ("**total with escalation**", "total_with_escalation", None)]
    for grp in ("5 min", "15 min", "all"):
        for lab, part, oldpart in pmap:
            e, c = gget("esc", grp, part), gget("ctrl", grp, part)
            if not len(e): continue
            o = om.get((grp, oldpart)) if oldpart else None
            L.append(f"| {grp} | {lab} | {f3(o) if o is not None else '-'} | {f3(c.iloc[0]) if len(c) else '-'} | {f3(e.iloc[0])} |")
    open(f"{O}/latency_with_escalation.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
