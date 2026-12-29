"""Written BEFORE the board is flashed or run: what the PC says the board must send for the 9,696 golden rows (9,657 with a reading).
PC decision = PC int8 reference output (results/device/golden_pc.csv q_out) >= Q_ESC; the payload is built on the PC from the golden raw readings and PC rule flags."""
import sys, json, hashlib, datetime, numpy as np, pandas as pd
sys.path.insert(0, "results/device/escalation_on_board/code"); import escalation_spec as S
O = "results/device/escalation_on_board"; G = np.load("data/interim/golden/golden_py.npz"); pc = pd.read_csv("results/device/golden_pc.csv")
rows, tot = [], {}
for k in range(int(G["n_series"])):
    step = int(G[f"s{k}_step"]); g = G[f"s{k}_g"].astype(np.float32); t = G[f"s{k}_t"]; X = G[f"s{k}_X"]; assert list(G["cols"][:4]) == ["r_range", "r_rate", "r_frozen", "r_pisa"]
    fl = ((X[:, 0] > .5).astype(int) | ((X[:, 1] > .5).astype(int) << 1) | ((X[:, 2] > .5).astype(int) << 2) | ((X[:, 3] > .5).astype(int) << 3))
    d = pc[pc.golden_id == k].sort_values("row"); assert len(d) == len(g) and (d.valid.to_numpy() == np.isfinite(g)).all()
    for r in np.flatnonzero(d.valid.to_numpy() & (d.q_out.to_numpy() >= S.Q_ESC)):
        b = S.build(step, int(r), int(t[r]), int(d.q_out.iloc[r]), int(fl[r]), g); rows.append(dict(golden_id=k, row=int(r), step=step, bytes=len(b), crc32=S.crc(b), sha256=hashlib.sha256(b).hexdigest()))
E_ = pd.DataFrame(rows); E_.to_csv(f"{O}/expected_payloads_from_pc.csv", index=False)
valid = pc[pc.valid]; out = dict(written_at=datetime.datetime.now().isoformat(timespec="seconds"), THR_S=S.THR_S, Q_ESC=S.Q_ESC, rows_total=len(pc), rows_with_reading=len(valid),
    sent_windows_pc=len(E_), sent_bytes_pc=int(E_.bytes.sum()), per_series={int(k): dict(step=int(g.step.iloc[0]), windows=len(g), bytes=int(g.bytes.sum())) for k, g in E_.groupby("golden_id")},
    by_step={int(k): dict(windows=len(g), bytes=int(g.bytes.sum()), share_of_scored=len(g) / int(((valid.golden_id.map(lambda i: int(G[f's{i}_step'])) == k)).sum())) for k, g in E_.groupby("step")},
    payload_bytes={5: S.payload_len(5), 15: S.payload_len(15)}, sha256_inputs={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in ("results/final_thresholds.json", "results/device/golden_pc.csv", "results/device/e20_export.json", "data/interim/golden/golden_py.npz")})
json.dump(out, open(f"{O}/expected_from_pc.json", "w"), indent=1)
open(f"{O}/expected_from_pc.md", "w").write(f"""# Expected from the PC (written before the board ran)

Written {out['written_at']}. Level: int8 score >= {S.Q_ESC} (THR_S {S.THR_S:.6f} from `results/final_thresholds.json`, output scale/zero point from `results/device/e20_export.json`).
PC decision = PC int8 reference (`results/device/golden_pc.csv`, TFLite int8 interpreter). Payload as in `scripts/device_bytes_per_day.py`, details in `code/escalation_spec.py`.

- rows: {len(pc)} golden rows, {len(valid)} with a reading
- **sent windows (PC): {len(E_)}**; **payload bytes (PC): {out['sent_bytes_pc']}**
- by sampling rate: {json.dumps(out['by_step'])}
- per series: {json.dumps(out['per_series'])}
- per-window payloads (length, CRC-32, SHA-256): `expected_payloads_from_pc.csv`
""")
print(open(f"{O}/expected_from_pc.md").read())
