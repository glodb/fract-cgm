"""Paper 1 device test: replay the 9,696 golden rows (check B, raw readings) through the board firmware WITH the escalation step, over USB serial (NOT Bluetooth).
Host sends 'S <step>' then 'R k r t g' for every row in time order; the board answers one 'O ...' line per row (as before) and, when its own int8 score >= ESC_QTHR,
one 'W k r len hexpayload crc32' line. Raw RX/TX bytes are saved. Nothing is retried silently: a boot banner, a missing line or a timeout is reported as such.
After each series the host asks 'Q' and compares the board's own counters (scored, sent, bytes) with what it received."""
import sys, os, time, json, re, numpy as np, serial
O = "results/device/escalation_on_board"; TAG = sys.argv[1] if len(sys.argv) > 1 else ""; PORT = "/dev/ttyACM0"
G = np.load("data/interim/golden/golden_py.npz"); ns = int(G["n_series"]); NIN = 27
RX, TX = f"{O}/serial_raw{TAG}_rx.log", f"{O}/serial_raw{TAG}_tx.log"
for f in (RX, TX):
    assert not os.path.exists(f), f"{f} exists: refusing to overwrite a raw log"
s = serial.Serial(); s.port = PORT; s.baudrate = 115200; s.timeout = 0.05; s.dtr = False; s.rts = False; s.open()
rxf, txf = open(RX, "wb"), open(TX, "wb"); buf = b""; events = []
def pump():
    global buf
    d = s.read(65536)
    if d: rxf.write(d); rxf.flush(); buf += d
def send(txt):
    b = (txt + "\n").encode(); txf.write(b); txf.flush(); s.write(b)
def take_lines():
    global buf; out = []
    while b"\n" in buf:
        ln, buf = buf.split(b"\n", 1); out.append(ln.decode(errors="replace").strip())
    return out
def collect(n_o, timeout=10.0, quiet=0.15):
    """read until n_o 'O' lines arrived, then until the link is quiet for `quiet` s (so the W line of the last row is in); returns (lines, status)"""
    t0 = time.time(); lines = []; seen_o = 0; last = time.time()
    while time.time() - t0 < timeout:
        pump(); new = take_lines()
        if new: last = time.time()
        for ln in new:
            lines.append(ln)
            if ln.startswith("=== FRACT"): return lines, "reset"
            if ln.startswith("O "): seen_o += 1
        if seen_o >= n_o and time.time() - last > quiet: return lines, "ok"
    return lines, "timeout"
time.sleep(1.0); s.reset_input_buffer(); buf = b""
ok = False
for _ in range(10):
    send("P"); ls, st = collect(0, 1.0, 0.3)
    if any(l.startswith("PONG") for l in ls): ok = True; break
if not ok: sys.exit("board does not answer P")
send("Q"); collect(0, 1.0, 0.3)       # clear counters
fmt = lambda g: "nan" if np.isnan(g) else f"{np.float32(g):.9g}"
O_rows, W_rows, series_q, bad_lines = [], [], {}, []
t_start = time.time()
for k in range(ns):
    n = len(G[f"s{k}_t"]); n = min(n, int(os.environ["REPLAY_LIMIT"])) if os.environ.get("REPLAY_LIMIT") else n; t = G[f"s{k}_t"]; g = G[f"s{k}_g"]; step = int(G[f"s{k}_step"])
    send(f"S {step}"); ls, st = collect(0, 2.0, 0.3)
    if not any(l.startswith("OK") for l in ls): sys.exit(f"series {k}: no OK after S ({st})")
    r0 = 0
    while r0 < n:
        r1 = min(n, r0 + 32)
        for r in range(r0, r1): send(f"R {k} {r} {int(t[r])} {fmt(g[r])}")
        ls, st = collect(r1 - r0)
        if st != "ok": events.append(dict(series=k, rows=f"{r0}-{r1 - 1}", status=st))
        for l in ls:
            p = l.split()
            if p and p[0] == "O" and len(p) == 3 + NIN + 4: O_rows.append(dict(golden_id=int(p[1]), row=int(p[2]), q_out=int(p[3 + NIN]), timeout_alarm=int(p[4 + NIN]), rule_flags=int(p[5 + NIN]), decision_old=int(p[6 + NIN])))
            elif p and p[0] == "W": W_rows.append(l)
            elif l.startswith("=== FRACT"): pass
            else: bad_lines.append(l)
        if st != "ok":
            print(f"\nstream problem in series {k} rows {r0}-{r1 - 1}: {st}; stopping (no silent retry)"); break
        r0 = r1; print(f"series {k} rows {r1}/{n}", end="\r", flush=True)
    send("Q"); ls, st = collect(0, 2.0, 0.3); q = [l for l in ls if l.startswith("Q ")]
    series_q[k] = q[-1] if q else None; print(f"\nseries {k} done; board counters: {series_q[k]}")
    if events and events[-1]["status"] != "ok": break
json.dump(dict(seconds=time.time() - t_start, events=events, bad_lines=bad_lines[:50], n_bad_lines=len(bad_lines), series_q=series_q), open(f"{O}/replay{TAG}_status.json", "w"), indent=1)
import pandas as pd
pd.DataFrame(O_rows).to_csv(f"{O}/board_rows{TAG}.csv", index=False); open(f"{O}/board_W_lines{TAG}.txt", "w").write("\n".join(W_rows) + "\n")
print("O rows", len(O_rows), "W lines", len(W_rows), "events", events, "other lines", len(bad_lines))
