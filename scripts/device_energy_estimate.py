"""Device plan Step 7 REPLACEMENT: DATASHEET-BASED ENERGY ESTIMATE (no measurement; no power meter was available). Energy = supply voltage x datasheet current x Step 5 latency.
Current values: ESP32-S3 Series Datasheet v2.2, Table 5-9 'Current Consumption in Modem-sleep Mode' (page 67, section 5.6.2), 3.3 V, 25 C; Typ1 = all peripheral clocks disabled,
Typ2 = all peripheral clocks enabled. The datasheet has no separate 'CPU-only active' table at 240/160/80 MHz; Table 5-9 (Wi-Fi clock-gated, CPU running) is the closest one.
Output: results/device/energy_estimate.csv and energy_estimate.md"""
import pandas as pd, numpy as np
V = 3.3
# (typ1_mA, typ2_mA) from Table 5-9, v2.2, p.67
I = {80:  dict(waiti=(22.0, 36.1), s32=(28.4, 42.6), s128=(35.1, 49.6)),
     160: dict(waiti=(27.6, 42.3), s32=(39.9, 54.6), s128=(54.4, 69.2)),
     240: dict(waiti=(32.9, 47.6), s32=(51.2, 65.9), s128=(72.4, 87.9))}
LS_UA = 240.0     # Table 5-10, Light-sleep, typ, p.68 (chips without PSRAM; the N16R8 module has 8 MB octal PSRAM: datasheet footnote says add 140 uA for 8 MB 8-line PSRAM at 3.3 V)
lat = pd.read_csv("results/device/latency_summary.csv"); rows = []
for mhz in (240, 160, 80):
    for smp, n in (("5 min", 288), ("15 min", 96)):
        t = lat[(lat.cpu_mhz == mhz) & (lat.sampling == smp) & (lat.part == "total")].iloc[0].median_us
        lo, hi = I[mhz]["s32"][0], I[mhz]["s128"][1]          # low: Typ1, 32-bit data access; high: Typ2, 128-bit data access
        for tag, i_ma in (("low", lo), ("high", hi)):
            e_uj = V * i_ma * t * 1e-3                         # V x mA x us x 1e-3 = uJ
            wait_ma = I[mhz]["waiti"][0 if tag == "low" else 1]
            day_compute_mj = n * e_uj * 1e-3
            idle_s = 86400 - n * t * 1e-6
            day_total_waiti_j = n * e_uj * 1e-6 + V * wait_ma * 1e-3 * idle_s
            day_total_ls_j = n * e_uj * 1e-6 + V * LS_UA * 1e-6 * idle_s
            rows.append(dict(cpu_mhz=mhz, sampling=smp, windows_per_day=n, bound=tag, active_current_mA=i_ma, median_total_latency_us=t, energy_per_window_uJ=e_uj,
                             compute_energy_per_day_mJ=day_compute_mj, idle_between_windows_waiti_mA=wait_ma, day_total_cpu_idling_J=day_total_waiti_j, day_total_light_sleep_between_J=day_total_ls_j))
d = pd.DataFrame(rows); d.to_csv("results/device/energy_estimate.csv", index=False)
L = ["# Energy per window and per day: DATASHEET-BASED ESTIMATE (not a measurement)", "",
"**This is an estimate computed from the ESP32-S3 datasheet, not a measured energy.** No power meter was available, so no energy was measured. Direct measurement (INA219 on the supply for per-window energy, and a USB meter or INA219 for idle, busy and duty-cycled averages) is future work.", "",
"## Formula", "", "energy per window = 3.3 V x I_active x t_window, with t_window = the median total latency of the window from Step 5 (`results/device/latency_summary.csv`, features + rules + forecaster + model `Invoke()`), at the same CPU frequency.",
"compute energy per day = windows per day x energy per window (288 windows at 5-min sampling, 96 at 15-min). The two extra day totals add what the chip draws between windows (see assumptions).", "",
"## Currents used (ESP32-S3 Series Datasheet v2.2, Table 5-9, page 67; 3.3 V, 25 C)", "",
"| CPU MHz | WAITI, dual core idle (Typ1 / Typ2 mA) | single core running 32-bit data access, other core idle (Typ1 / Typ2 mA) | single core running 128-bit data access, other core idle (Typ1 / Typ2 mA) |", "|---|---|---|---|"]
for m in (240, 160, 80): L.append(f"| {m} | {I[m]['waiti'][0]} / {I[m]['waiti'][1]} | {I[m]['s32'][0]} / {I[m]['s32'][1]} | {I[m]['s128'][0]} / {I[m]['s128'][1]} |")
L += ["", "Typ1 = all peripheral clocks disabled; Typ2 = all peripheral clocks enabled (datasheet footnotes). Light-sleep (Table 5-10, page 68): 240 uA typ.", "",
"## Results (3.3 V; chip only)", "", "Low bound = Typ1 current of the 32-bit-data-access row; high bound = Typ2 current of the 128-bit-data-access row (ESP-NN kernels use the S3 vector instructions, so the model part may draw more than the 32-bit row).", "",
"| CPU MHz | sampling | windows/day | median window latency (us) | energy per window, low - high (uJ) | compute energy per day, low - high (mJ) |", "|---|---|---|---|---|---|"]
for mhz in (240, 160, 80):
    for smp in ("5 min", "15 min"):
        a = d[(d.cpu_mhz == mhz) & (d.sampling == smp)]; lo, hi = a[a.bound == "low"].iloc[0], a[a.bound == "high"].iloc[0]
        L.append(f"| {mhz} | {smp} | {int(lo.windows_per_day)} | {lo.median_total_latency_us:.1f} | {lo.energy_per_window_uJ:.2f} - {hi.energy_per_window_uJ:.2f} | {lo.compute_energy_per_day_mJ:.2f} - {hi.compute_energy_per_day_mJ:.2f} |")
L += ["", "Whole-day totals if the chip idles between windows (the firmware that was timed does not sleep) or sleeps (hypothetical, not implemented):", "",
"| CPU MHz | sampling | day total, CPU idling in WAITI between windows, low - high (J) | day total, light-sleep between windows, low - high (J) |", "|---|---|---|---|"]
for mhz in (240, 160, 80):
    for smp in ("5 min", "15 min"):
        a = d[(d.cpu_mhz == mhz) & (d.sampling == smp)]; lo, hi = a[a.bound == "low"].iloc[0], a[a.bound == "high"].iloc[0]
        L.append(f"| {mhz} | {smp} | {lo.day_total_cpu_idling_J:.0f} - {hi.day_total_cpu_idling_J:.0f} | {lo.day_total_light_sleep_between_J:.1f} - {hi.day_total_light_sleep_between_J:.1f} |")
L += ["", "Reading the numbers: the energy of the detector's own computation is microjoules per window and millijoules per day; the whole-day total is dominated by what the chip draws while waiting, so the choice of idle state matters far more than the CPU frequency or the model.", "",
"## Assumptions and limits", "",
"- Datasheet v2.2 has no table of 'CPU-only active' current at 240, 160 and 80 MHz. Table 5-9 (Modem-sleep, Wi-Fi clock-gated, CPU running) is used as the closest published figure; the exact code mix of this firmware (float C features, int8 ESP-NN model from flash cache) is not one of the datasheet's test loads, hence the low-high range.",
"- Supply 3.3 V as in the datasheet; chip only. Board losses (regulator, USB-to-serial bridge, LEDs), the octal PSRAM (present on the N16R8 module but not initialised; the datasheet says the PSRAM adds current, e.g. 140 uA in light-sleep for 8 MB 8-line PSRAM) and the 16 MB flash are not included. The datasheet states that Table 5-9 values apply to chips without PSRAM, whose consumption 'might be higher'.",
"- Current is taken as constant during a window and equal to the table value; flash-cache misses, the 100 Hz FreeRTOS tick and the second core's idle state are not modelled (the benchmark task runs on core 1 and core 0 idles, which matches the 'other core in idle state' wording).",
"- Latency is the Step 5 median of the total per window at the same frequency; the maximum (interruptions) is ignored. Latencies were measured at 80, 160 and 240 MHz in separate builds.",
"- Light-sleep between windows is a hypothetical design: wake-up time and energy, RTC timer power and the BLE/radio are neglected, and the timed firmware does not implement it.",
"- Radio energy is not included (Wi-Fi and BLE were off); sending bytes costs additional energy that is not estimated here.",
"- Direct measurement is future work: INA219 or equivalent on the supply for per-window energy, plus idle, busy and duty-cycled averages as in the test plan Step 7."]
open("results/device/energy_estimate.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[18:44]))
