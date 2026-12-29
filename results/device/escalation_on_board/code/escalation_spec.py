"""Escalation step, payload definition shared by the PC expectation and the checks (paper 1 device test; nothing here changes a model, threshold or locked file).
Level: int8 score >= Q_ESC, the smallest int8 output whose dequantised logit >= logit(THR_S), THR_S from results/final_thresholds.json,
output scale and zero point from results/device/e20_export.json (same formula as scripts/device_bytes_per_day.py line 13).
Payload (scripts/device_bytes_per_day.py lines 17-19, 25-26): 8-byte header = window id u16, timestamp u32, int8 score, rule-flag byte;
then the raw readings of the 360-minute window (72 readings at 5 min, 24 at 15 min) as uint16 on the regular grid, 0xFFFF = missing. All little endian.
Choices that the byte-count definition leaves open (written down here, not tuned):
  window id   = number of scheduled ticks since the series start (u16, wraps), i.e. the row index r;
  timestamp   = the t_min the host gives the board (minutes since series start), u32;
  score       = the int8 model output of THAT window (board: its own; PC: the PC int8 reference);
  flag byte   = bit0 range, bit1 rate, bit2 frozen, bit3 pisa rule flags (same bits as the 'O' reply of the replay firmware);
  readings    = round-half-up of the float32 reading in mg/dL (Shanghai 0.1 mmol/L readings are rounded to whole mg/dL), oldest first, the current reading last,
                slots before the series start and missing readings = 0xFFFF;
  a row without a reading is not scored and sends nothing."""
import json, struct, zlib, numpy as np
THR_S = json.load(open("results/final_thresholds.json"))["THR_S"]
EX = json.load(open("results/device/e20_export.json")); SO, ZO = EX["output_scale"], EX["output_zero_point"]
Q_ESC = int(np.ceil(np.log(THR_S / (1 - THR_S)) / SO + ZO - 1e-9))
HDR = 8
def nwin(step): return 360 // step
def payload_len(step): return HDR + 2 * nwin(step)
def rnd(g):
    return 0xFFFF if not np.isfinite(g) else int(np.floor(np.float32(g) + np.float32(0.5)))
def build(step, r, t, score, flags, readings_upto_r):
    """readings_upto_r: float array of the readings of slots 0..r (NaN = missing)."""
    n = nwin(step); w = [0xFFFF] * n; seg = readings_upto_r[max(0, r - n + 1): r + 1]
    for i, g in enumerate(seg): w[n - len(seg) + i] = rnd(g)
    return struct.pack("<HIbB", r & 0xFFFF, int(t) & 0xFFFFFFFF, int(score), int(flags)) + struct.pack(f"<{n}H", *w)
def crc(b): return zlib.crc32(b) & 0xFFFFFFFF
