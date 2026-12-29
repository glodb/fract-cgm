"""Device plan Step 4 (main venv): replay the golden set through the board over USB serial and save the RAW serial log.
  Check A (model only):  host sends the PC int8 input tensors ('M'), board returns the int8 output.
  Check B (end to end):  host sends raw readings in time order ('R'), board runs C features + rules + forecaster + model, returns int8 input, int8 output, timeout and rule flags.
Raw logs (everything received / sent, byte for byte) go to results/device/serial_raw_<check>_rx.log / _tx.log, so the comparison can be re-run WITHOUT the board:
  python scripts/device_replay.py --check B --from-log      (rebuilds results/device/golden_board_B.csv from the RX log)
Resumable: results/device/step4_progress_<check>.json stores the next row per series; a rerun re-sends the series from its start (the board has no memory across series
resets) but records only new rows. A board reset (boot banner in the stream) is logged and the batch is re-sent. Serial transfer time is NOT used for any latency number."""
import sys, os, re, time, json, argparse
import numpy as np, pandas as pd
D = "results/device"; GP, GI = "data/interim/golden/golden_py.npz", "data/interim/golden/golden_int8.npz"
ap = argparse.ArgumentParser(); ap.add_argument("--check", choices=["A", "B"], required=True); ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--from-log", action="store_true"); ap.add_argument("--tag", default="", help="suffix for the output files (e.g. _noesp for a diagnostic build)"); ap.add_argument("--limit", type=int, default=0, help="debug: stop after this many rows per series (not for the final run)"); a = ap.parse_args()
RX, TX, PR_, OUT = f"{D}/serial_raw_{a.check}{a.tag}_rx.log", f"{D}/serial_raw_{a.check}{a.tag}_tx.log", f"{D}/step4_progress_{a.check}{a.tag}.json", f"{D}/golden_board_{a.check}{a.tag}.csv"
G = np.load(GP); I = np.load(GI); ns = int(G["n_series"]); NIN = 27
def parse_rx(path):
    """last occurrence of every (k, r) wins; returns dict. Lines: 'O k r q0..q26 qout to flags dec'  |  'A k r qout'. Also counts boot banners."""
    rec, resets = {}, 0
    for ln in open(path, "rb").read().decode(errors="replace").splitlines():
        t = ln.split()
        if ln.startswith("=== FRACT"): resets += 1
        elif t and t[0] == "O" and len(t) == 3 + NIN + 4: rec[(int(t[1]), int(t[2]))] = [int(v) for v in t[3:]]
        elif t and t[0] == "A" and len(t) == 4: rec[(int(t[1]), int(t[2]))] = [int(t[3])]
    return rec, resets
def write_csv(rec):
    rows = []
    for (k, r), v in sorted(rec.items()):
        if a.check == "B": rows.append(dict(golden_id=k, row=r, **{f"q{i}": v[i] for i in range(NIN)}, q_out=v[NIN], timeout_alarm=v[NIN + 1], rule_flags=v[NIN + 2], decision=v[NIN + 3]))
        else: rows.append(dict(golden_id=k, row=r, q_out=v[0]))
    pd.DataFrame(rows).to_csv(OUT, index=False); return len(rows)
if a.from_log:
    rec, rs = parse_rx(RX); print("rows", write_csv(rec), "board resets seen in log:", rs); sys.exit(0)
import serial
s = serial.Serial(); s.port = a.port; s.baudrate = 115200; s.timeout = 0.2; s.dtr = False; s.rts = False; s.open()
rxf, txf = open(RX, "ab"), open(TX, "ab"); buf = b""
def pump(t=0.05):
    global buf
    d = s.read(65536)
    if d: rxf.write(d); rxf.flush(); buf += d
def send(txt):
    b = (txt + "\n").encode(); txf.write(b); txf.flush(); s.write(b)
def lines_until(prefix, n, timeout=8.0):
    """collect n lines starting with prefix; returns None if a boot banner shows up (board reset) or timeout"""
    global buf; got = []; t0 = time.time()
    while len(got) < n and time.time() - t0 < timeout:
        pump()
        while b"\n" in buf:
            ln, buf = buf.split(b"\n", 1); ln = ln.decode(errors="replace").strip()
            if ln.startswith("=== FRACT"): return None
            if ln.startswith(prefix): got.append(ln)
    return got if len(got) == n else None
time.sleep(1.0); s.reset_input_buffer(); buf = b""
for _ in range(10):
    send("P"); r = lines_until("PONG", 1, 2.0)
    if r: break
else: sys.exit("board does not answer P (is the replay firmware flashed?)")
prog = json.load(open(PR_)) if os.path.exists(PR_) else {"next": [0] * ns, "resets": 0}
fmt = lambda g: "nan" if np.isnan(g) else f"{np.float32(g):.9g}"
for k in range(ns):
    n = len(G[f"s{k}_t"]); n = min(n, a.limit) if a.limit else n; t = G[f"s{k}_t"]; g = G[f"s{k}_g"]; step = int(G[f"s{k}_step"]); qin = I[f"s{k}_qin"]
    start = prog["next"][k]
    if start >= n: continue
    while True:                                   # (re)run the series from its start; record only rows >= start
        ok = True
        if a.check == "B":
            send(f"S {step}")
            if not lines_until("OK", 1): ok = False
        r0 = 0 if a.check == "B" else start       # check A is stateless: no need to replay
        while ok and r0 < n:
            r1 = min(n, r0 + a.batch)
            for r in range(r0, r1): send(f"R {k} {r} {int(t[r])} {fmt(g[r])}" if a.check == "B" else f"M {k} {r} " + " ".join(str(int(v)) for v in qin[r]))
            if lines_until("O" if a.check == "B" else "A", r1 - r0) is None: ok = False; break
            if r1 > start: prog["next"][k] = r1; json.dump(prog, open(PR_, "w"))
            r0 = r1; print(f"series {k} rows {r1}/{n}", end="\r", flush=True)
        if ok: break
        prog["resets"] += 1; json.dump(prog, open(PR_, "w")); print(f"\nboard reset or timeout in series {k} (logged); waiting and re-sending the series"); time.sleep(2); s.reset_input_buffer(); buf = b""
        for _ in range(10):
            send("P")
            if lines_until("PONG", 1, 2.0): break
    print(f"\nseries {k} done")
rec, rs = parse_rx(RX); print("rows in log", write_csv(rec), "boot banners in the RX log:", rs, "resets handled by this script:", prog["resets"])
