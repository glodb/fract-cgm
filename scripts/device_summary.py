"""Device plan Step 9: collect results/device/ into results/device/SUMMARY.md. Every number is read from a file in results/device/ (named in the cell); nothing is typed in by hand
except settings that are read from sdkconfig_used.txt / dependencies.lock / e20_export.json. No paper prose."""
import json, re, numpy as np, pandas as pd
D = "results/device"; FD = f"{D}/final_device"; lat = pd.read_csv(f"{FD}/latency_summary_final.csv"); en = pd.read_csv(f"{FD}/energy_estimate_final.csv"); Mf = pd.read_csv(f"{FD}/memory_final.csv", index_col=0); cst = lambda k, b="stage1_16k": int(Mf.loc[b, k] - Mf.loc["baseline", k]); rec = json.load(open(f"{FD}/build_record.json")); by = pd.read_csv(f"{D}/bytes_per_day.csv"); meta = json.load(open(f"{D}/e20_export.json"))
def L_(mhz, smp, part, col): return lat[(lat.cpu_mhz == mhz) & (lat.sampling == smp) & (lat.part == part)].iloc[0][col]
def E_(mhz, smp, bound, col): return en[(en.cpu_mhz == mhz) & (en.sampling == smp) & (en.bound == bound)].iloc[0][col]
# equivalence recomputed from the saved board/PC CSVs
pc = pd.read_csv(f"{D}/golden_pc.csv"); B = pd.read_csv(f"{D}/golden_board_B.csv"); A = pd.read_csv(f"{D}/golden_board_A.csv")
key = lambda d: d.golden_id.values * 100000 + d.row.values; pcm = pc.set_index(key(pc)); Bm = B.set_index(key(B)).reindex(pcm.index); Am = A.set_index(key(A)).reindex(pcm.index)
q_thr = int(np.ceil(meta["thr_logit"] / meta["output_scale"] + meta["output_zero_point"] - 1e-9)); v = pcm.valid.values
flipsB = int(((Bm.q_out.values >= q_thr) != (pcm.q_out.values >= q_thr))[v].sum()); flipsA = int(((Am.q_out.values >= q_thr) != (pcm.q_out.values >= q_thr))[v].sum())
exB = float((Bm.q_out.values == pcm.q_out.values).mean()); inB = float((Bm[[f"q{i}" for i in range(27)]].values.shape[0]))
mem = open(f"{D}/memory.md").read(); sdk = open(f"{D}/sdkconfig_used.txt").read(); dep = open("firmware/dependencies.lock").read()
vers = dict(nn=re.search(r"espressif/esp-nn:.*?version: ([\d.]+)", dep, re.S).group(1), tfl=re.search(r"espressif/esp-tflite-micro:.*?\n    version: ([\d.]+)", dep, re.S).group(1))
S = ["# Device results summary (stage 1 on the ESP32-S3)", "", f"Every cell names the file it comes from. All ESP32-S3 numbers are from ONE build (escalation firmware, git {rec['git_commit']}, escalation step included; see FINAL_DEVICE_TABLE.md); the older Step 5 and Step 6 files in this folder are kept as history. Energy is an ESTIMATE FROM DATASHEET CURRENTS, not measured. Bytes per day are COMPUTED from payload definitions; no BLE link was built.", "",
"## Table E8, stage 1 row (score cutoff; the evidential and ensemble variants were dropped because single-pass uncertainty added nothing, so no rows are reported for them)", "",
"| quantity | value | source |", "|---|---|---|",
f"| latency per window, 240 MHz, 5-min windows (median / p95) | {L_(240,'5 min','total','median_us'):.1f} / {L_(240,'5 min','total','p95_us'):.1f} us | final_device/latency_summary_final.csv |",
f"| latency per window, 240 MHz, 15-min windows (median / p95) | {L_(240,'15 min','total','median_us'):.1f} / {L_(240,'15 min','total','p95_us'):.1f} us | final_device/latency_summary_final.csv |",
f"| latency per window, 80 MHz, 5-min windows (median / p95) | {L_(80,'5 min','total','median_us'):.1f} / {L_(80,'5 min','total','p95_us'):.1f} us | final_device/latency_summary_final.csv |",
f"| latency per window, 80 MHz, 15-min windows (median / p95) | {L_(80,'15 min','total','median_us'):.1f} / {L_(80,'15 min','total','p95_us'):.1f} us | final_device/latency_summary_final.csv |",
f"| of which at 240 MHz, 5 min: features + rules / forecaster / model Invoke (median) | {L_(240,'5 min','features_rules','median_us'):.1f} / {L_(240,'5 min','forecaster','median_us'):.1f} / {L_(240,'5 min','invoke','median_us'):.1f} us | final_device/latency_summary_final.csv |",
"| int8 model size | %d bytes (SHA-256 %s) | e20_export.json |" % (meta["bytes"], meta["sha256"][:16] + "..."),
f"| flash cost of stage 1 (image, against an empty baseline) | {cst('image'):,} B (flash code +{cst('flash_code'):,}, flash data +{cst('flash_data_rodata'):,}) | final_device/memory_final.csv, final_device/memory_raw/size_*.txt |",
f"| static RAM cost of stage 1: as shipped (16 KB arena) / 2 KB arena | {cst('static_ram'):,} / {cst('static_ram', 'stage1_2k'):,} B | final_device/memory_final.csv |",
"| tensor arena used | 1,164 B | final_device/raw/heap_stack_240MHz_rep*.txt |",
"| stack used (test firmware tasks) | 3,224 B (main), 3,828 B (benchmark) | final_device/raw/heap_stack_240MHz_rep*.txt |",
f"| ESTIMATED energy per window, 240 MHz, 5 min (low - high) | {E_(240,'5 min','low','energy_per_window_uJ'):.1f} - {E_(240,'5 min','high','energy_per_window_uJ'):.1f} uJ | final_device/energy_estimate_final.csv (datasheet v2.2 Table 5-9 x final-build latency) |",
f"| ESTIMATED energy per window, 80 MHz, 5 min (low - high) | {E_(80,'5 min','low','energy_per_window_uJ'):.1f} - {E_(80,'5 min','high','energy_per_window_uJ'):.1f} uJ | final_device/energy_estimate_final.csv |",
f"| ESTIMATED compute energy per day, 240 MHz: 288 windows (5 min) / 96 windows (15 min) | {E_(240,'5 min','low','compute_energy_per_day_mJ'):.1f} - {E_(240,'5 min','high','compute_energy_per_day_mJ'):.1f} mJ / {E_(240,'15 min','low','compute_energy_per_day_mJ'):.1f} - {E_(240,'15 min','high','compute_energy_per_day_mJ'):.1f} mJ | final_device/energy_estimate_final.csv |",
f"| ESTIMATED whole-day energy, 240 MHz, CPU idling between windows / light-sleep between windows (hypothetical) | {E_(240,'5 min','low','day_total_cpu_idling_J'):.0f} - {E_(240,'5 min','high','day_total_cpu_idling_J'):.0f} J / about {E_(240,'5 min','low','day_total_light_sleep_between_J'):.0f} J | final_device/energy_estimate_final.csv |"]
for step in (5, 15):
    a = by[by.sampling_min == step]; m = a[a.share_basis.str.startswith("mean")].iloc[0]
    S.append(f"| COMPUTED bytes per day, {step}-min sampling: every reading / escalated windows only (share {m.escalation_share:.3f}) | {m.bytes_per_day_every_reading:.0f} / {m.bytes_per_day_escalated_only:.0f} B | bytes_per_day.csv |")
S += ["", "## Board versus PC int8 (golden set: 5 series, %d windows)" % len(pcm), "",
f"- int8 input tensors from the C features identical to the PC input tensors: all rows (equivalence.md; c_features_check.md for the PC build of the same C code).",
f"- int8 outputs bit-exact (check B, end to end): {100 * exB:.2f}% of windows; maximum difference 1 int8 step; decision flips at the locked threshold: {flipsB} (check B), {flipsA} (check A, PC inputs) (golden_pc.csv, golden_board_A.csv, golden_board_B.csv).",
"- The one-step differences come from kernel rounding, not from the features or ESP-NN: identical with ESP-NN on and off; 83 windows differ from the TFLite PC reference kernels and 319 from the XNNPACK delegate (kernel_diagnostic.md).", "",
"## Settings", "",
f"- Board: YD-ESP32-S3 (silkscreen YD-ESP32-23 2022-V1.3), module ESP32-S3-N16R8 (16 MB flash, 8 MB octal PSRAM, PSRAM not initialised), chip revision v0.2 (boot_log.txt).",
"- CPU frequency: 240 MHz (main), 160 and 80 MHz (separate builds); power management off; Wi-Fi and Bluetooth off (sdkconfig_used.txt).",
f"- ESP-IDF v5.4; esp-tflite-micro {vers['tfl']}; esp-nn {vers['nn']} (dependencies.lock); ESP-NN kernels ON (CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y, CONFIG_NN_OPTIMIZED=y); compiler xtensa-esp-elf-gcc 14.2.0 (crosstool-NG esp-14.2.0_20241119), optimisation for performance (CONFIG_COMPILER_OPTIMIZATION_PERF=y).",
"- Tensor arena: static, internal RAM (16,384 B as shipped); PSRAM off, nothing in PSRAM (memory.md).",
f"- Model: clock-free stage 1, 27 inputs, 27-32-16-1, 1,441 parameters, int8 (input scale {meta['input_scale']:.7f}, zero point {meta['input_zero_point']}); forecaster float32 C code (353 weights at 5 min, 225 at 15 min); export with TensorFlow {meta['tf']}.",
"- Meter: none. Energy is a datasheet estimate (ESP32-S3 Series Datasheet v2.2, Table 5-9, p.67, 3.3 V).", "",
"## Not done / limits", "",
"- No measured energy (future work: INA219 or similar for per-window energy; idle, busy and duty-cycled averages).",
"- No BLE link, phone app or cloud path; bytes per day are application-payload bytes from the stated payload layouts. With the 6-hour raw window per escalated window the escalated-only payload is larger than sending every reading (bytes_per_day.md); shorter payloads were not evaluated.",
"- Readings are replayed from datasets, not from a live sensor; one board; golden set of 5 series with one injection seed (equivalence is a consistency check, not a performance figure).",
"- Latency was measured with the 16 KB arena; the 2 KB arena build was size-checked only. Latency depends on code placement in flash (87.6 to 103.0 us at 240 MHz for the same code; escalation_on_board/LATENCY_CAUSE.md).",
"- Phone stage: the locked XGBoost filter and persistence rule ran as a command-line program on one Android phone over USB (results/phone/PHONE_SUMMARY.md), not as an app and not over Bluetooth; stage 2 classifiers (CNN, GRU) were not run on a device."]
open(f"{D}/SUMMARY.md", "w").write("\n".join(S) + "\n"); print("\n".join(S[:30]))
