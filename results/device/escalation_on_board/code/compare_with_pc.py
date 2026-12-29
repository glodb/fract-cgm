"""Compares what the board SENT (board_W_lines.txt) with what the PC expects (expected_payloads_from_pc.csv, written before the run). Reports sent windows, bytes,
missed and extra windows, payload differences, damaged or lost messages. Nothing is tuned; disagreements are listed with the board and PC int8 scores."""
import sys, re, json, hashlib, zlib, numpy as np, pandas as pd
sys.path.insert(0, "results/device/escalation_on_board/code"); import escalation_spec as S
O = "results/device/escalation_on_board"; TAG = sys.argv[1] if len(sys.argv) > 1 else ""
exp = pd.read_csv(f"{O}/expected_payloads_from_pc.csv"); pcr = pd.read_csv("results/device/golden_pc.csv"); br = pd.read_csv(f"{O}/board_rows{TAG}.csv"); st = json.load(open(f"{O}/replay{TAG}_status.json"))
G = np.load("data/interim/golden/golden_py.npz")
rec, damaged, dup = {}, [], []
for ln in open(f"{O}/board_W_lines{TAG}.txt").read().splitlines():
    p = ln.split()
    try:
        assert p[0] == "W" and len(p) == 6; k, r, L = int(p[1]), int(p[2]), int(p[3]); assert re.fullmatch(r"[0-9a-f]*", p[4]) and len(p[4]) == 2 * L; b = bytes.fromhex(p[4]); c = int(p[5], 16)
        if zlib.crc32(b) & 0xFFFFFFFF != c: raise ValueError("crc")
    except Exception as e:
        damaged.append(dict(line=ln[:80], why=str(e)[:30])); continue
    if (k, r) in rec: dup.append((k, r))
    rec[(k, r)] = b
steps = {k: int(G[f"s{k}_step"]) for k in range(int(G["n_series"]))}
bset = set(rec); eset = set(zip(exp.golden_id, exp.row)); missed = sorted(eset - bset); extra = sorted(bset - eset); both = sorted(eset & bset)
pcq = pcr.set_index(["golden_id", "row"]).q_out; bq = br.set_index(["golden_id", "row"]).q_out
same = [x for x in both if hashlib.sha256(rec[x]).hexdigest() == exp.set_index(["golden_id", "row"]).sha256[x]]
diff = [x for x in both if x not in same]
# board self-consistency: does every row the board scored with q >= Q_ESC have exactly one message, and no other message?
valid = pcr.set_index(["golden_id", "row"]).valid; should = {x for x in bq.index if valid[x] and bq[x] >= S.Q_ESC}
lost_by_board = sorted(should - bset); unexpected_by_board = sorted(bset - should)
def desc(x): return dict(golden_id=x[0], row=x[1], pc_int8=int(pcq[x]), board_int8=int(bq[x]) if x in bq.index else None)
bytes_board = sum(len(b) for b in rec.values()); bytes_pc = int(exp.bytes.sum()); per = {}
for k in steps: per[k] = dict(step=steps[k], pc_windows=int((exp.golden_id == k).sum()), board_windows=sum(1 for x in rec if x[0] == k), pc_bytes=int(exp[exp.golden_id == k].bytes.sum()), board_bytes=sum(len(b) for x, b in rec.items() if x[0] == k), board_counter=st["series_q"][str(k)])
def pc_payload(x):
    k, r = x; step = steps[k]; g = G[f"s{k}_g"].astype(np.float32); X = G[f"s{k}_X"]
    fl = int((X[r, 0] > .5) | ((X[r, 1] > .5) << 1) | ((X[r, 2] > .5) << 2) | ((X[r, 3] > .5) << 3))
    return S.build(step, r, int(G[f"s{k}_t"][r]), int(pcq[x]), fl, g)
FIELDS = [("id", 0, 2), ("timestamp", 2, 6), ("score", 6, 7), ("flags", 7, 8), ("window", 8, 999)]
def where(a, b): return sorted({n for n, i, j in FIELDS for q in range(i, min(j, len(a))) if a[q] != b[q]})
pd_diff = [dict(desc(x), fields_differing=where(rec[x], pc_payload(x))) for x in diff]
out = dict(rows_replayed=len(br), board_O_lines_missing=int(9696 - len(br)), stream_events=st["events"], other_lines=st["n_bad_lines"], expected_windows_pc=len(eset), expected_bytes_pc=bytes_pc, board_windows=len(rec), board_bytes=bytes_board,
    windows_in_both=len(both), identical_payloads=len(same), payload_differs=pd_diff,
    missed_by_board=[desc(x) for x in missed], extra_from_board=[dict(desc(x), payload_bytes=len(rec[x])) for x in extra], damaged_messages=damaged, duplicate_messages=dup, lost_vs_board_own_decision=[desc(x) for x in lost_by_board],
    message_without_board_decision=[desc(x) for x in unexpected_by_board], per_series=per)
json.dump(out, open(f"{O}/comparison{TAG}.json", "w"), indent=1, default=int); print(json.dumps({k: v for k, v in out.items() if k != "per_series"}, indent=1, default=int)); print(json.dumps(per, indent=1, default=int))
