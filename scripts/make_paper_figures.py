"""Paper 1 figures. Every plotted number is read from a file under results/ (nothing typed in); the plotted table of each figure is written next to it as CSV.
Usage: .venv/bin/python scripts/make_paper_figures.py [fig1 fig2 ...]   ->  results/figures/paper1/figN_*.{png,pdf}, results/figures/paper1/data/figN_*.csv
Figures: 1 headline comparison (test pass) | 2 recall per type (test pass) | 3 unseen attack types | 4 device cost (the simulator-study figures of the working repo are not part of this repository)."""
import sys, re, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from src import figstyle as S
S.apply()
R = "results"; OUT = f"{R}/figures/paper1"; DATA = f"{OUT}/data"; os.makedirs(DATA, exist_ok=True)
NAME = {"cascade": "Cascade (stage 1 + filter)", "stage1_alone": "Stage 1 alone", "kalman_chi2": "Kalman + chi-square", "cusum": "CUSUM", "iforest": "Isolation Forest", "autoencoder_large": "Autoencoder (9.4k params)"}
TYPE = {"pisa": "Compression low (PISA)", "frozen": "Frozen sensor", "dropout": "Dropout", "noise_spike": "Noise burst / spike", "drift": "Sensor drift",
        "bias": "Bias injection", "ramp": "Ramp", "replay": "Replay", "delay": "Delay", "stealthy_meal": "Stealthy meal", "hypo_masking": "Hypo masking (shape-preserving)",
        "hypo_masking_naive": "Hypo masking (plateau)", "hypo_masking_real_only": "Hypo masking (shape-preserving only)", "ALL_ex_drift": "All types except drift"}
FAULTS = ["frozen", "noise_spike", "pisa", "dropout", "drift"]; ATTACKS = ["hypo_masking_naive", "replay", "bias", "delay", "stealthy_meal", "ramp", "hypo_masking"]


def want(n): return len(sys.argv) < 2 or n in sys.argv[1:]


def fig1():
    T = pd.read_csv(f"{R}/final_table.csv", dtype={"operating_point": str}); T = T[(T.timeout == 0) & T.operating_point.isin(["0.1", "0.2", "0.3", "0.5"])]
    order = ["kalman_chi2", "cusum", "iforest", "autoencoder_large", "stage1_alone", "cascade"]                       # baselines first, highlighted methods on top
    style = {"cascade": (S.BLUE, "o", 2.2, 5), "stage1_alone": (S.ORANGE, "s", 2.0, 4), "kalman_chi2": (S.NEUTRALS[0], "^", 1.3, 2), "cusum": (S.NEUTRALS[1], "D", 1.3, 2),
             "iforest": (S.NEUTRALS[2], "v", 1.3, 2), "autoencoder_large": (S.NEUTRALS[3], "P", 1.3, 2)}
    fig, axs = plt.subplots(1, 2, figsize=(S.W_FULL, 3.15), gridspec_kw=dict(wspace=0.28)); keep = []
    for ax, rate, ttl, lab in ((axs[0], 5, "5-min series: 78 persons, 5,957 events", "a"), (axs[1], 15, "15-min series: 18 persons, 1,007 events", "b")):
        for m in order:
            d = T[(T.sampling_min == rate) & (T.method == m)].sort_values("fa_per_day"); c, mk, lw, z = style[m]
            ax.errorbar(d.fa_per_day, d.recall60, yerr=[d.recall60 - d.recall60_lo, d.recall60_hi - d.recall60], color=c, marker=mk, ms=6 if m in ("cascade", "stage1_alone") else 5, lw=lw,
                        elinewidth=0.9, capsize=2, zorder=z, mec=S.SURFACE, mew=0.8)
            keep.append(d.assign(figure_panel=lab))
        ax.axvline(0.2, color=S.INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.text(0.2, 1.01, "0.2 target", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=S.INK2)
        ax.set_xlabel("Realised false alarms per patient-day"); ax.set_ylabel("Event recall within 60 min" if rate == 5 else ""); ax.set_ylim(0, 0.52); ax.set_xlim(0, 0.74 if rate == 5 else 1.35)
        ax.set_title(ttl, pad=15); S.panel_label(ax, lab)
    e5 = T[(T.sampling_min == 5) & (T.method == "cascade")].sort_values("fa_per_day").iloc[-1]; s5 = T[(T.sampling_min == 5) & (T.method == "stage1_alone")].sort_values("fa_per_day").iloc[-1]
    axs[0].annotate("Cascade", (e5.fa_per_day, e5.recall60), (9, 3), textcoords="offset points", color=S.INK, fontsize=8, fontweight="bold")
    axs[0].annotate("Stage 1 alone", (s5.fa_per_day, s5.recall60), (9, -4), textcoords="offset points", ha="left", color=S.INK, fontsize=8, fontweight="bold")
    e15 = T[(T.sampling_min == 15) & (T.method == "cascade")].sort_values("fa_per_day").iloc[-1]; s15 = T[(T.sampling_min == 15) & (T.method == "stage1_alone")].sort_values("fa_per_day").iloc[-1]
    axs[1].annotate("Cascade", (e15.fa_per_day, e15.recall60), (-4, 9), textcoords="offset points", ha="right", color=S.INK, fontsize=8, fontweight="bold")
    axs[1].annotate("Stage 1 alone", (s15.fa_per_day, s15.recall60), (-6, 7), textcoords="offset points", ha="right", color=S.INK, fontsize=8, fontweight="bold")
    fig.text(0.5, -0.255, "Thresholds were set on validation persons. At 15 min the cascade realises more false alarms than stage 1, so the two curves are not at equal false alarms.", ha="center", fontsize=7.4, color=S.INK2)
    h = [Line2D([0], [0], color=style[m][0], marker=style[m][1], lw=style[m][2], ms=5.5, mec=S.SURFACE, label=NAME[m]) for m in ("cascade", "stage1_alone", "kalman_chi2", "cusum", "iforest", "autoencoder_large")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.15), columnspacing=1.8, handlelength=2.2)
    S.save(fig, f"{OUT}/fig1_headline"); pd.concat(keep).to_csv(f"{DATA}/fig1_headline.csv", index=False)


LABEL_PT = {"pisa": "Pressure on sensor", "frozen": "Frozen", "noise_spike": "Noise / spike", "drift": "Drift", "bias": "Bias"}      # per-type figure only; other figures keep TYPE


def fig2():
    C = pd.read_csv(f"{R}/final_per_type_ci.csv", dtype={"operating_point": str}); C = C[(C.sampling_min == 5) & (C.operating_point == "0.2")].set_index("type")
    W = C.rename(columns={"stage1_alone": "s1"}); N = C.n_events
    mark = {"dropout": "\u2020", "drift": "\u2021"}
    fig, axs = plt.subplots(2, 1, figsize=(S.W_FULL, 5.6), gridspec_kw=dict(height_ratios=[len(FAULTS), len(ATTACKS)], hspace=0.30), sharex=True)
    for ax, types, ttl in ((axs[0], FAULTS, "Faults"), (axs[1], ATTACKS, "Attacks")):
        ty = sorted(types, key=lambda t: C.loc[t, "cascade"]); y = np.arange(len(ty))
        for yi, t in zip(y, ty):
            r = C.loc[t]
            ax.plot([r.stage1_lo, r.stage1_hi], [yi - 0.14] * 2, color=S.ORANGE, lw=1.1, zorder=2); ax.plot([r.cascade_lo, r.cascade_hi], [yi + 0.14] * 2, color=S.BLUE, lw=1.1, zorder=2)
        ax.scatter(C.loc[ty, "stage1_alone"], y - 0.14, s=34, marker="s", color=S.ORANGE, edgecolor=S.SURFACE, linewidth=0.8, zorder=4)
        ax.scatter(C.loc[ty, "cascade"], y + 0.14, s=38, marker="o", color=S.BLUE, edgecolor=S.SURFACE, linewidth=0.8, zorder=5)
        ax.set_yticks(y); ax.set_yticklabels([f"{LABEL_PT.get(t, TYPE[t])}{mark.get(t, '')}  (n = {int(N[t]):,})" for t in ty]); ax.set_xlim(-0.02, 1.04); ax.set_ylim(-0.7, len(ty) - 0.3); ax.set_title(ttl)
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.36, right=0.975, top=0.93, bottom=0.09)
    real = pd.read_csv(f"{R}/final_table.csv", dtype={"operating_point": str}).query("sampling_min == 5 and timeout == 0 and operating_point == '0.2' and method == 'cascade'").fa_per_day.iloc[0]
    axs[1].set_xlabel("Event recall within 60 min (95% person-level bootstrap interval)")
    fig.legend(handles=[Line2D([0], [0], marker="o", color=S.BLUE, lw=1.1, mfc=S.BLUE, mec=S.SURFACE, ms=6.5, label="FRACT"), Line2D([0], [0], marker="s", color=S.ORANGE, lw=1.1, mfc=S.ORANGE, mec=S.SURFACE, ms=6, label="Stage 1 alone")],
               loc="upper right", bbox_to_anchor=(0.985, 0.955), ncol=2)
    S.save(fig, f"{OUT}/fig4_per_type"); C.reset_index().to_csv(f"{DATA}/fig2_per_type.csv", index=False)
    open(f"{OUT}/captions.md", "a").write(f"\n**Fig. 4.** Event recall within 60 min per type at the 0.2 false-alarm target (realised {real:.2f} per patient-day for the cascade), 5-min series, locked test pass, timeout off. "
        "n = events pooled over 10 injection seeds; whiskers = 95% patient-level bootstrap CI (2,000 draws) from the stored per-person counts (scripts/final_per_type_ci.py; point estimates identical to final_per_type.csv). "
        "\u2020 Dropout is handled by the device timeout rule, not by the model, so the model recall is zero by design. \u2021 Only the first 60 min of a multi-day drift are scored. "
        "The cascade's gain over stage 1 is concentrated in the attack types (stealthy meal +0.14, replay +0.15, bias +0.11, delay +0.06, paired CIs exclude zero); on frozen sensor and plateau hypo masking stage 1 alone is slightly higher (-0.02).\n")


def fig3():
    L = pd.read_csv(f"{R}/loto_curve_points.csv"); L = L[(L.part == "held_out") & (np.isclose(L.target_fa, 0.2))]
    T3 = dict(TYPE, hypo_masking="Hypo masking (both versions removed)", hypo_masking_real_only="Hypo masking (shape-preserving only removed)")
    fig, axs = plt.subplots(2, 1, figsize=(S.W_FULL, 7.0), gridspec_kw=dict(hspace=0.42)); keep = []
    for ax, rate, lab in ((axs[0], 5, "a   5-min series"), (axs[1], 15, "b   15-min series")):
        d = L[L.sampling_min == rate].sort_values("recall_alltypes").reset_index(drop=True); y = np.arange(len(d)); keep.append(d)
        for yi, r in d.iterrows():
            ax.plot([r.lo_ci_low, r.lo_ci_high], [yi - 0.12, yi - 0.12], color=S.ORANGE, lw=1.1, alpha=0.9, zorder=2); ax.plot([r.all_ci_low, r.all_ci_high], [yi + 0.12, yi + 0.12], color=S.BLUE, lw=1.1, alpha=0.9, zorder=2)
        ax.scatter(d.recall_leaveout, y - 0.12, s=36, marker="s", color=S.ORANGE, edgecolor=S.SURFACE, lw=0.8, zorder=4); ax.scatter(d.recall_alltypes, y + 0.12, s=40, marker="o", color=S.BLUE, edgecolor=S.SURFACE, lw=0.8, zorder=5)
        ax.set_yticks(y); ax.set_yticklabels([T3.get(t, t) for t in d.heldout]); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.7, len(d) - 0.3); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Recall on the held-out type at 0.2 false alarms / day (95% patient-bootstrap CI)"); ax.set_title(lab.split("   ")[1], pad=8); S.panel_label(ax, lab.split("   ")[0])
    fig.legend(handles=[Line2D([0], [0], marker="o", color=S.BLUE, ms=6.5, mec=S.SURFACE, lw=1.1, label="Trained on all types"), Line2D([0], [0], marker="s", color=S.ORANGE, ms=6, mec=S.SURFACE, lw=1.1, label="Trained without that type")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0)); S.save(fig, f"{OUT}/fig3_unseen_types"); pd.concat(keep).to_csv(f"{DATA}/fig3_unseen_types.csv", index=False)


def fig4():
    FD = f"{R}/device/final_device"; Lt = pd.read_csv(f"{FD}/latency_summary_final.csv"); Lt = Lt[Lt.sampling.isin(["5 min", "15 min"])]; E = pd.read_csv(f"{FD}/energy_estimate_final.csv"); B = pd.read_csv(f"{R}/device/bytes_per_day.csv")
    Mf = pd.read_csv(f"{FD}/memory_final.csv", index_col=0); cost = lambda k, b="stage1_16k": int(Mf.loc[b, k] - Mf.loc["baseline", k])
    m_items = [("Flash: code", cost("flash_code")), ("Flash: data", cost("flash_data_rodata")), ("Static RAM, 16 KB arena", cost("static_ram")), ("Static RAM, 2 KB arena", cost("static_ram", "stage1_2k"))]
    fig, axs = plt.subplots(2, 2, figsize=(S.W_FULL, 6.6), gridspec_kw=dict(hspace=0.75, wspace=0.62, width_ratios=[1, 1.05]))
    ax = axs[0, 0]; parts = [("features_rules", "Features + rules", S.BLUE), ("forecaster", "Forecaster", S.ORANGE), ("invoke", "int8 network", S.AQUA), ("escalation_step", "Flag and packing", S.INK2)]; xs, xt, rows = [], [], []; x = 0
    for mhz in (80, 160, 240):
        for s_ in ("5 min", "15 min"):
            bot = 0; d = Lt[(Lt.cpu_mhz == mhz) & (Lt.sampling == s_)].set_index("part").median_us
            for k, nm, c in parts:
                ax.bar(x, d[k], 0.78, bottom=bot, color=c, edgecolor=S.SURFACE, linewidth=1.2, label=nm if (mhz == 80 and s_ == "5 min") else None); bot += d[k]
            ax.text(x, bot + 5, f"{d['total']:.0f}", ha="center", va="bottom", fontsize=7.5, color=S.INK); rows.append(dict(cpu_mhz=mhz, sampling=s_, **{k: d[k] for k, _, _ in parts}, total=d["total"])); xt.append(x); x += 1
        x += 0.7
    ax.set_xticks(xt); ax.set_xticklabels(["5", "15"] * 3, fontsize=7.5); ax.set_ylim(0, 310); ax.set_ylabel("Median time per window (µs)")
    for i, mhz in enumerate((80, 160, 240)): ax.text(np.mean(xt[2 * i:2 * i + 2]), -0.13, f"{mhz} MHz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=S.INK, fontweight="bold")
    ax.set_xlabel("Sampling interval (min)", labelpad=22); ax.legend(loc="upper right", ncol=1, fontsize=7.5); ax.set_title("Latency per window"); S.panel_label(ax, "a"); ax.grid(axis="x", visible=False)
    ax = axs[0, 1]; yv = np.arange(len(m_items))[::-1]; ax.barh(yv, [v for _, v in m_items], 0.55, color=S.BLUE, edgecolor=S.SURFACE)
    for yi, (n, v) in zip(yv, m_items): ax.text(v + 600, yi, f"{v:,} B", va="center", fontsize=7.5, color=S.INK)
    ax.set_yticks(yv); ax.set_yticklabels([n for n, _ in m_items]); ax.set_xlim(0, 46000); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.set_xlabel("Added by stage 1 (bytes)"); ax.set_title("Memory cost on the board"); S.panel_label(ax, "b"); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax = axs[1, 0]; xs, xt = [], []; x = 0; en_rows = []
    for mhz in (80, 160, 240):
        for s_ in ("5 min", "15 min"):
            d = E[(E.cpu_mhz == mhz) & (E.sampling == s_)].set_index("bound").energy_per_window_uJ; ax.plot([x, x], [d["low"], d["high"]], color=S.BLUE, lw=5, solid_capstyle="round"); xt.append(x); en_rows.append(dict(cpu_mhz=mhz, sampling=s_, low_uJ=d["low"], high_uJ=d["high"])); x += 1
        x += 0.7
    ax.set_xticks(xt); ax.set_xticklabels(["5", "15"] * 3, fontsize=7.5); ax.set_ylim(0, 50); ax.set_ylabel("Energy per window (µJ)")
    for i, mhz in enumerate((80, 160, 240)): ax.text(np.mean(xt[2 * i:2 * i + 2]), -0.13, f"{mhz} MHz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=S.INK, fontweight="bold")
    ax.set_xlabel("Sampling interval (min)", labelpad=22); ax.set_title("Energy: datasheet estimate, not measured"); S.panel_label(ax, "c"); ax.grid(axis="x", visible=False)
    ax.text(0.99, 0.04, "bar = range between the low and high current bound", transform=ax.transAxes, fontsize=7.5, color=S.INK2, ha="right", va="bottom")
    ax = axs[1, 1]; b = B[B.share_basis == "mean over 10 test seeds"].set_index("sampling_min"); lo = B[B.share_basis == "lowest seed"].set_index("sampling_min"); hi = B[B.share_basis == "highest seed"].set_index("sampling_min"); xb = np.arange(2); wd = 0.26
    strm = pd.Series({5: 288 * 9, 15: 96 * 9})      # phone stream: 9 bytes per reading (phone_cli/MESSAGE.md)
    ax.bar(xb - wd - 0.01, b.bytes_per_day_every_reading.loc[[5, 15]], wd, color="#9a9a9a", edgecolor=S.SURFACE, label="Every reading (6 B)"); ax.bar(xb, b.bytes_per_day_escalated_only.loc[[5, 15]], wd, color=S.BLUE, edgecolor=S.SURFACE, label="Escalated windows only"); ax.bar(xb + wd + 0.01, strm.loc[[5, 15]], wd, color=S.ORANGE, edgecolor=S.SURFACE, label="Phone stream (9 B)")
    ax.errorbar(xb, b.bytes_per_day_escalated_only.loc[[5, 15]], yerr=[b.bytes_per_day_escalated_only.loc[[5, 15]].values - lo.bytes_per_day_escalated_only.loc[[5, 15]].values, hi.bytes_per_day_escalated_only.loc[[5, 15]].values - b.bytes_per_day_escalated_only.loc[[5, 15]].values], fmt="none", ecolor=S.INK, elinewidth=0.9, capsize=2.5)
    for i, s_ in enumerate((5, 15)):
        ax.text(i - wd - 0.01, b.bytes_per_day_every_reading.loc[s_] + 60, f"{b.bytes_per_day_every_reading.loc[s_]:,.0f}", ha="center", fontsize=7); ax.text(i, hi.bytes_per_day_escalated_only.loc[s_] + 60, f"{b.bytes_per_day_escalated_only.loc[s_]:,.0f}", ha="center", fontsize=7); ax.text(i + wd + 0.01, strm.loc[s_] + 60, f"{strm.loc[s_]:,.0f}", ha="center", fontsize=7)
    ax.set_xticks(xb); ax.set_xticklabels(["5 min", "15 min"]); ax.set_ylabel("Application bytes per day"); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.set_ylim(0, 4300); ax.legend(loc="upper right", fontsize=7); ax.set_title("Bytes per day (computed)"); S.panel_label(ax, "d"); ax.grid(axis="x", visible=False)
    S.save(fig, f"{OUT}/fig4_device"); pd.DataFrame(rows).to_csv(f"{DATA}/fig4a_latency.csv", index=False); pd.DataFrame(m_items, columns=["item", "bytes"]).to_csv(f"{DATA}/fig4b_memory.csv", index=False); pd.DataFrame(en_rows).to_csv(f"{DATA}/fig4c_energy_estimate.csv", index=False); B.assign(phone_stream_bytes_per_day=B.windows_per_day * 9).to_csv(f"{DATA}/fig4d_bytes_per_day.csv", index=False)


def fig4a():
    """Panel a of the device figure alone (latency per window, medians; same data and drawing as fig4 panel a)."""
    Lt = pd.read_csv(f"{R}/device/final_device/latency_summary_final.csv"); Lt = Lt[Lt.sampling.isin(["5 min", "15 min"])]
    fig, ax = plt.subplots(figsize=(4.6, 3.6)); parts = [("features_rules", "Features + rules", S.BLUE), ("forecaster", "Forecaster", S.ORANGE), ("invoke", "int8 network", S.AQUA), ("escalation_step", "Flag and packing", S.INK2)]; xt = []; x = 0; rows = []
    for mhz in (80, 160, 240):
        for s_ in ("5 min", "15 min"):
            bot = 0; d = Lt[(Lt.cpu_mhz == mhz) & (Lt.sampling == s_)].set_index("part").median_us
            for k, nm, c in parts:
                ax.bar(x, d[k], 0.78, bottom=bot, color=c, edgecolor=S.SURFACE, linewidth=1.2, label=nm if (mhz == 80 and s_ == "5 min") else None); bot += d[k]
            ax.text(x, bot + 5, f"{d['total']:.0f}", ha="center", va="bottom", fontsize=8, color=S.INK); rows.append(dict(cpu_mhz=mhz, sampling=s_, **{k: d[k] for k, _, _ in parts}, total=d["total"])); xt.append(x); x += 1
        x += 0.7
    ax.set_xticks(xt); ax.set_xticklabels(["5", "15"] * 3); ax.set_ylim(0, 310); ax.set_ylabel("Median time per window (µs)")
    for i, mhz in enumerate((80, 160, 240)): ax.text(np.mean(xt[2 * i:2 * i + 2]), -0.13, f"{mhz} MHz", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=S.INK, fontweight="bold")
    ax.set_xlabel("Sampling interval (min)", labelpad=22); ax.legend(loc="upper right", ncol=1); ax.set_title("Latency per window"); ax.grid(axis="x", visible=False)
    S.save(fig, f"{OUT}/fig4a_latency"); pd.DataFrame(rows).to_csv(f"{DATA}/fig4a_latency_alone.csv", index=False)


for n, f in (("fig1", fig1), ("fig2", fig2), ("fig3", fig3), ("fig4", fig4), ("fig4a", fig4a)):
    if want(n): f(); print("wrote", n)
