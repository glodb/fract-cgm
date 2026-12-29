"""Paper 1: latency_summary_final.csv in the schema of results/device/latency_summary.csv (cpu_mhz, sampling, part, median_us, p95_us, max_us), from the final build's raw timings
(results/device/final_device/raw/raw_<MHz>MHz_rep<N>.csv: 3 repeats x 5 passes x 9,696 windows, escalation firmware git 3d8b2d0). Per repeat the statistic is computed over the 5 passes; the file gives
median = mean over the 3 repeats of the per-repeat median, p95 and max = worst over the 3 repeats. part: features_rules, forecaster, invoke, escalation_step, total (= tick + Invoke + escalation step)."""
import glob, re, numpy as np, pandas as pd
F = "results/device/final_device"; rows = []
for mhz in (240, 160, 80):
    for smp, sel in (("5 min", lambda d: d.step_min == 5), ("15 min", lambda d: d.step_min == 15), ("all", lambda d: d.step_min > 0)):
        acc = {}
        for f in sorted(glob.glob(f"{F}/raw/raw_{mhz}MHz_rep*.csv")):
            d = pd.read_csv(f); d = d[sel(d)]; assert d["pass"].nunique() == 5
            parts = {"features_rules": (d.tick_cycles - d.forecaster_cycles) / mhz, "forecaster": (d.forecaster_cycles[d.forecaster_cycles > 0]) / mhz, "invoke": d.invoke_cycles / mhz,
                     "escalation_step": d.esc_cycles / mhz, "total": (d.tick_cycles + d.invoke_cycles + d.esc_cycles) / mhz}
            for k, v in parts.items(): acc.setdefault(k, []).append((v.median(), np.percentile(v, 95), v.max(), len(v)))
        for k, l in acc.items():
            a = np.array(l); rows.append(dict(cpu_mhz=mhz, sampling=smp, part=k, count=int(a[:, 3].sum()), repeats=len(l), median_us=a[:, 0].mean(), p95_us=a[:, 1].max(), max_us=a[:, 2].max(), method="cycle counter / cpu_hz; mean of 3 repeat medians; worst p95 and max of 3 repeats; escalation firmware 3d8b2d0"))
pd.DataFrame(rows).to_csv(f"{F}/latency_summary_final.csv", index=False); d = pd.DataFrame(rows); print(d[(d.part == "total") & (d.sampling != "all")][["cpu_mhz", "sampling", "median_us", "p95_us", "max_us"]].round(2).to_string())
