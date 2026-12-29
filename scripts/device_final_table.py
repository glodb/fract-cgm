"""Paper 1, device numbers from ONE build (the committed escalation firmware, git 3d8b2d0). Reads only results/device/final_device/ (raw timings, size reports, heap/stack lines),
writes results/device/final_device/latency_final_summary.csv, memory_final.csv, energy_estimate_final.csv/.md and results/device/FINAL_DEVICE_TABLE.md.
Nothing under results/ outside these files is read for numbers except the old Step 5/6 values quoted for the 'range caused by code placement' line (results/device/latency_summary.csv).
Energy: estimate from datasheet currents (ESP32-S3 datasheet v2.2, Table 5-9, p.67), NOT measured; formula and currents identical to scripts/device_energy_estimate.py."""
import glob, re, json, subprocess, pandas as pd, numpy as np
F = "results/device/final_device"; V = 3.3
rows = []
for f in sorted(glob.glob(f"{F}/raw/raw_*MHz_rep*.csv")):
    m = re.search(r"raw_(\d+)MHz_rep(\d+)", f); mhz, rep = int(m.group(1)), int(m.group(2)); d = pd.read_csv(f)
    assert d["pass"].nunique() == 5 and len(d) == 48480
    for smp, g in (("5 min", d[d.step_min == 5]), ("15 min", d[d.step_min == 15]), ("all", d)):
        us = lambda c: c / mhz                                           # cycles / MHz = microseconds
        tot = us(g.tick_cycles + g.invoke_cycles + g.esc_cycles); fr = us(g.tick_cycles - g.forecaster_cycles); fc = us(g.forecaster_cycles[g.forecaster_cycles > 0])
        rows.append(dict(cpu_mhz=mhz, repeat=rep, sampling=smp, n=len(g), total_median_us=tot.median(), total_p95_us=np.percentile(tot, 95), total_max_us=tot.max(),
                         features_rules_median_us=fr.median(), forecaster_median_us=fc.median(), invoke_median_us=us(g.invoke_cycles).median(), escalation_step_median_us=us(g.esc_cycles).median(),
                         escalation_step_max_us=us(g.esc_cycles).max(), sent_windows_per_pass=int(g.sent.sum() / 5)))
S = pd.DataFrame(rows).sort_values(["cpu_mhz", "sampling", "repeat"], ascending=[False, True, True]); S.to_csv(f"{F}/latency_final_summary.csv", index=False)
three = lambda a, k=1: " / ".join(f"{x:.{k}f}" for x in a)
# memory (idf.py size outputs of the final builds)
def size(path):
    t = open(path).read(); g = lambda pat: int(re.search(pat, t, re.S).group(1))
    return dict(image=g(r"Total image size:\s*(\d+)"), flash_code=g(r"Flash Code\s*│\s*(\d+)"), flash_data_rodata=g(r"\.rodata\s*│\s*(\d+)"), data=g(r"DIRAM.*?\.data\s*│\s*(\d+)"), bss=g(r"DIRAM.*?\.bss\s*│\s*(\d+)"), diram_text=g(r"DIRAM.*?\.text\s*│\s*(\d+)"))
M = {k: size(f"{F}/memory_raw/size_{k}.txt") for k in ("baseline", "stage1_16k", "stage1_2k", "full240")}
import os
for k, v in M.items(): v["static_ram"] = v["data"] + v["bss"]; v["image"] = os.path.getsize(f"firmware_rebuilds/final_src/build_{k}/fract_stage1.bin")   # .bin file size, as in the old memory table
pd.DataFrame(M).T.to_csv(f"{F}/memory_final.csv")
hs = {}
for f in sorted(glob.glob(f"{F}/raw/heap_stack_240MHz_rep*.txt")):
    t = open(f).read(); hs[f] = (int(re.search(r"main_task_stack_high_water_free_bytes=(\d+)", t).group(1)), [int(x) for x in re.findall(r"bench_task_stack_high_water_free_bytes=(\d+)", t)], int(re.search(r"arena_used=(\d+)", t).group(1)), int(re.search(r"arena_reserved=(\d+)", t).group(1)))
main_free = {v[0] for v in hs.values()}; bench_free = {x for v in hs.values() for x in v[1]}; arena_used = {v[2] for v in hs.values()}; arena_res = {v[3] for v in hs.values()}
# energy estimate: same formula/currents as scripts/device_energy_estimate.py, with the latencies of this build (median over the 3 repeats of the per-repeat median, total incl. escalation step)
I = {80: dict(waiti=(22.0, 36.1), s32=(28.4, 42.6), s128=(35.1, 49.6)), 160: dict(waiti=(27.6, 42.3), s32=(39.9, 54.6), s128=(54.4, 69.2)), 240: dict(waiti=(32.9, 47.6), s32=(51.2, 65.9), s128=(72.4, 87.9))}
LS_UA = 240.0; en = []
for mhz in (240, 160, 80):
    for smp, n in (("5 min", 288), ("15 min", 96)):
        t = S[(S.cpu_mhz == mhz) & (S.sampling == smp)].total_median_us.mean()
        for tag, i_ma in (("low", I[mhz]["s32"][0]), ("high", I[mhz]["s128"][1])):
            e_uj = V * i_ma * t * 1e-3; wait = I[mhz]["waiti"][0 if tag == "low" else 1]; idle_s = 86400 - n * t * 1e-6
            en.append(dict(cpu_mhz=mhz, sampling=smp, windows_per_day=n, bound=tag, active_current_mA=i_ma, median_total_latency_us=t, energy_per_window_uJ=e_uj, compute_energy_per_day_mJ=n * e_uj * 1e-3,
                           idle_between_windows_waiti_mA=wait, day_total_cpu_idling_J=n * e_uj * 1e-6 + V * wait * 1e-3 * idle_s, day_total_light_sleep_between_J=n * e_uj * 1e-6 + V * LS_UA * 1e-6 * idle_s))
E = pd.DataFrame(en); E.to_csv(f"{F}/energy_estimate_final.csv", index=False)
def ev(mhz, smp, col): a = E[(E.cpu_mhz == mhz) & (E.sampling == smp)]; return a[a.bound == "low"].iloc[0][col], a[a.bound == "high"].iloc[0][col]
L = ["# Energy per window and per day with the final-build latencies: ESTIMATE FROM DATASHEET CURRENTS, NOT MEASURED", "",
     "**This is an estimate from datasheet currents, not measured.** No power meter was available; no energy was measured. It replaces nothing: the old file `results/device/energy_estimate.md` (Step 5 latencies, older code placement) is unchanged.", "",
     "Formula and currents are the same as in `results/device/energy_estimate.md` (`scripts/device_energy_estimate.py`): energy per window = 3.3 V x I_active x t_window; I_active low = Typ1 current of the 32-bit-data-access row, high = Typ2 current of the 128-bit-data-access row (ESP32-S3 datasheet v2.2, Table 5-9, p.67); idle states from Table 5-9 (WAITI) and Table 5-10 (light-sleep 240 uA). Chip only, 3.3 V, board losses and radio not included.",
     "t_window = **mean over the three repeats of the median total latency of this build, including the escalation step** (`latency_final_summary.csv`, tick + model Invoke + escalation step). 288 windows per day at 5 min, 96 at 15 min.", "",
     "| CPU MHz | sampling | windows/day | latency used (us) | energy per window, low - high (uJ) | compute energy per day, low - high (mJ) |", "|---|---|---|---|---|---|"]
for mhz in (240, 160, 80):
    for smp in ("5 min", "15 min"):
        lo, hi = ev(mhz, smp, "energy_per_window_uJ"); dl, dh = ev(mhz, smp, "compute_energy_per_day_mJ"); L.append(f"| {mhz} | {smp} | {288 if smp == '5 min' else 96} | {ev(mhz, smp, 'median_total_latency_us')[0]:.1f} | {lo:.2f} - {hi:.2f} | {dl:.2f} - {dh:.2f} |")
L += ["", "Whole-day totals (CPU idling in WAITI between windows, as the timed firmware does / light-sleep between windows, hypothetical, not implemented):", "", "| CPU MHz | sampling | day total, WAITI idle, low - high (J) | day total, light-sleep, low - high (J) |", "|---|---|---|---|"]
for mhz in (240, 160, 80):
    for smp in ("5 min", "15 min"):
        a, b = ev(mhz, smp, "day_total_cpu_idling_J"); c, d_ = ev(mhz, smp, "day_total_light_sleep_between_J"); L.append(f"| {mhz} | {smp} | {a:.0f} - {b:.0f} | {c:.1f} - {d_:.1f} |")
L += ["", "Same limits as the old file: no CPU-only 'active' table exists in the datasheet for these frequencies (Table 5-9, Wi-Fi clock-gated modem-sleep, is the closest); the code mix of this firmware is not that of the datasheet test; PSRAM present on the module but not used; the escalation payload transfer (USB in the test, Bluetooth in a product) is NOT included. Direct measurement (INA219 on the supply) is future work."]
open(f"{F}/energy_estimate_final.md", "w").write("\n".join(L) + "\n")
# final table
src = open("firmware_escalation/main/main.cc", "rb").read()
rec = json.load(open(f"{F}/build_record.json")); T = ["# Final device table (paper 1): one build", "",
     f"Build: committed escalation firmware, git `{rec['git_commit']}` (tree `firmware_escalation/`, tree hash `{rec['tree_hash']}`); ESP-IDF {rec['idf']}; {rec['compiler']}; esp-tflite-micro {rec['tflm']}; optimisation for performance; PSRAM off; Wi-Fi/BLE off; escalation step on (int8 level -50 = THR_S 0.0846). Settings and file hashes: `final_device/build_record.json`. Sending in the test was over USB serial, not Bluetooth; payload transfer time is not in any number below.", "",
     "## Latency per window, with the escalation step included (microseconds; repeat 1 / 2 / 3; cycle counter, Step 5 method, 5 passes over 9,696 golden windows per repeat)", "",
     "| CPU MHz | windows | median | p95 | max |", "|---|---|---|---|---|"]
for mhz in (240, 160, 80):
    for smp in ("5 min", "15 min"):
        a = S[(S.cpu_mhz == mhz) & (S.sampling == smp)].sort_values("repeat"); T.append(f"| {mhz} | {smp} | {three(a.total_median_us)} | {three(a.total_p95_us)} | {three(a.total_max_us)} |")
T += ["", "Parts at 240 MHz, 5 min windows (median, mean of 3 repeats): " + ", ".join(f"{n} {S[(S.cpu_mhz == 240) & (S.sampling == '5 min')][c].mean():.2f} us" for n, c in (("features + rules", "features_rules_median_us"), ("forecaster", "forecaster_median_us"), ("model Invoke", "invoke_median_us"), ("escalation step", "escalation_step_median_us"))) + "."]
T += ["", f"**Range caused by code placement:** the same model and features measured 87.6 to 103.0 us (median, 240 MHz) depending only on where the code sits in flash (padding test, `results/device/escalation_on_board/LATENCY_CAUSE.md`); the numbers above are for this one build.", "",
      "## Memory of this build (bytes, `idf.py size`)", "", "| item | stage 1 (deployment-like), 16,384 B arena | stage 1, 2,048 B arena | empty baseline | stage 1 cost (16 KB arena, minus baseline) | full test firmware (what was timed) |", "|---|---|---|---|---|---|"]
for lab, k in (("application image (.bin)", "image"), ("flash code (.text)", "flash_code"), ("flash data (.rodata)", "flash_data_rodata"), ("static RAM (.data + .bss)", "static_ram")):
    T.append(f"| {lab} | {M['stage1_16k'][k]:,} | {M['stage1_2k'][k]:,} | {M['baseline'][k]:,} | {M['stage1_16k'][k] - M['baseline'][k]:,} | {M['full240'][k]:,} |")
T += ["", f"Tensor arena: reserved 16,384 B (or 2,048 B in the 2 KB build), used {', '.join(f'{x:,}' for x in sorted(arena_used))} B (`arena_used_bytes()` on the board). Stack (full test firmware, board reading, 3 repeats agree: {len(main_free) == 1 and len(bench_free) == 1}): main task 8,192 B configured, {', '.join(f'{x:,}' for x in sorted(main_free))} B free = {', '.join(f'{8192 - x:,}' for x in sorted(main_free))} B used; benchmark task 16,384 B configured, {', '.join(f'{x:,}' for x in sorted(bench_free))} B free = {', '.join(f'{16384 - x:,}' for x in sorted(bench_free))} B used. The stack of the stage-1-only variant was not read on the board.", "",
      "Old Step 6 memory table (`results/device/memory.md`): built 2026-12-22 14:05 from the stage-1 variant of `firmware/` at commit 8415675 (after the Step 5 timing build 81b62cc, before the escalation step), 251,616 B image, no escalation code. The old Step 5 latency table came from the full test firmware at commit 81b62cc, a different code layout.", "",
      "## Energy per window: estimate from datasheet currents, not measured (3.3 V, low - high, uJ; latencies above incl. escalation step; `final_device/energy_estimate_final.md`)", "", "| CPU MHz | 5 min windows | 15 min windows |", "|---|---|---|"]
for mhz in (240, 160, 80):
    a = ev(mhz, "5 min", "energy_per_window_uJ"); b = ev(mhz, "15 min", "energy_per_window_uJ"); T.append(f"| {mhz} | {a[0]:.1f} - {a[1]:.1f} | {b[0]:.1f} - {b[1]:.1f} |")
open("results/device/FINAL_DEVICE_TABLE.md", "w").write("\n".join(T) + "\n"); print("\n".join(T))
