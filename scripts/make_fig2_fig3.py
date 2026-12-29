"""Paper 1, Figure 2 (injection examples) and Figure 3 (recall vs realised false alarms). Matplotlib only. Nothing is retrained, rescored or changed.
Usage: .venv/bin/python scripts/make_fig2_fig3.py [fig2] [fig3]
 fig2 -> results/figures/paper1/fig2_injection_examples.{png,pdf}: one panel per injected type (12), 5-min series of DEVELOPMENT persons only (validation-role group 1, the persons on which the
         DEV1 thresholds were set; injection seed 300, the same call as scripts/final_table.py). No test person is loaded. Selection rule (no looking, no tuning): among the DEV1 5-min events of that
         type that have no other event inside the plotted window, take the one whose duration is the median (lower median on ties). No person id is printed or saved.
 fig3 -> results/figures/paper1/fig3_recall_vs_fa.{png,pdf}: rows of results/final_table.csv with sampling_min == 5, timeout == 0, operating_point in {0.1, 0.2, 0.3, 0.5}.
Colour style as in the other paper-1 figures (src/figstyle.py); markers and line styles also separate the series in greyscale.
Selection records (no ids, no glucose values): results/figures/paper1/data/fig2_selection.csv, fig3_rows.csv."""
import sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from src import figstyle as S, inject as I
S.apply()
OUT = "results/figures/paper1"; DATA = f"{OUT}/data"; os.makedirs(DATA, exist_ok=True)
want = lambda n: len(sys.argv) < 2 or n in sys.argv[1:]
TITLE = {"pisa": "Pressure on sensor", "frozen": "Frozen", "dropout": "Dropout", "noise_spike": "Noise / spike", "drift": "Drift", "bias": "Bias",
         "ramp": "Ramp", "replay": "Replay", "delay": "Delay", "stealthy_meal": "Stealthy meal", "hypo_masking": "Hypo masking (shape-preserving)", "hypo_masking_naive": "Hypo masking (plateau)"}


STRICT = ("bias", "ramp", "stealthy_meal"); JUMP = 15.0      # mg/dL per 5-min reading (3 mg/dL/min). 10 was tried first and left no candidate for bias and ramp, so it was relaxed to 15 (one change, decided from the candidate counts, not from the plots)


def fig2():
    from src import protocol as PR, evalset as ES
    a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
    dev = ES.pick_persons_group(a, SP, "val", 8, 2, 1)                                  # DEV1 (validation-role group 1), same call as scripts/final_table.py
    ser = [s for s in ES.load_series(dev, a, SP, "val", PR.MAX_DAYS) if int(s.sampling_min.iloc[0]) == 5]
    outs, evs = [], []
    for s in ser:
        o, e = I.inject_series(s, seed=300); outs.append(o); evs.append(e)             # injection seed 300 = DEV1
    print("DEV1 5-min series:", len(ser), "events:", sum(len(e) for e in evs), flush=True)
    fig, axs = plt.subplots(4, 3, figsize=(S.W_FULL, 8.0)); axs = axs.ravel(); rows = []
    for ax, typ in zip(axs, I.ALL_TYPES):
        cand = []
        for k, (o, e) in enumerate(zip(outs, evs)):
            for r in e[e.type == typ].itertuples():
                dur = (r.end - r.start).total_seconds() / 60; pad = pd.Timedelta(minutes=max(120, 0.75 * dur) if typ != "drift" else 24 * 60)
                w = o[(o.timestamp >= r.start - pad) & (o.timestamp <= r.end + pad)]
                if len(w) < 20 or w.glucose_mgdl.isna().mean() > 0.05: continue
                if typ in STRICT:                                                           # bias, ramp, stealthy meal: 2 h of readings before the event, no gaps, no big natural jump nearby
                    pre = o[(o.timestamp >= r.start - pd.Timedelta(minutes=120)) & (o.timestamp < r.start)]
                    if len(pre) < 24 or pre.glucose_obs.isna().any() or w.glucose_mgdl.isna().any() or w.glucose_obs.isna().any(): continue
                    if np.abs(np.diff(w.glucose_mgdl.to_numpy(float))).max() > JUMP: continue       # largest change of the TRUE glucose between two readings, whole plotted window
                ids = set(w.event_id.unique()) - {-1}
                if ids - {r.event_id}: continue                                          # another event inside the window: skip, so the panel shows one event only
                cand.append((dur, k, r, w, pad))
        n_all = sum(int((e.type == typ).sum()) for e in evs)
        if not cand:
            ax.set_title(TITLE[typ]); ax.text(0.5, 0.5, "no clean example\nin DEV1 5-min", transform=ax.transAxes, ha="center", va="center"); rows.append(dict(type=typ, n_events_dev1_5min=n_all, n_candidates=0)); continue
        cand.sort(key=lambda c: c[0]); dur, k, r, w, pad = cand[(len(cand) - 1) // 2]
        unit, div = ("days", 1440.0) if typ == "drift" else ("h", 60.0)
        t = (w.timestamp - r.start).dt.total_seconds().to_numpy() / 60 / div
        ax.axvspan(0, dur / div, facecolor="#fde3d3", edgecolor="#f5b896", hatch="///", lw=0, zorder=0)
        ax.plot(t, w.glucose_mgdl.to_numpy(float), color=S.NEUTRALS[2], lw=2.4, solid_capstyle="butt", zorder=2)             # original: wide grey line
        ax.plot(t, w.glucose_obs.to_numpy(float), color=S.BLUE, lw=1.1, zorder=3)                                    # changed: thin black line
        ax.set_title(TITLE[typ]); ax.set_xlabel(f"Time from event start ({unit})"); ax.set_ylabel("Glucose (mg/dL)")
        ax.set_xlim(t.min(), t.max()); ax.margins(y=0.08); ax.grid(False)
        rows.append(dict(type=typ, n_events_dev1_5min=n_all, n_candidates=len(cand), chosen_duration_min=round(dur, 1), window_min=round(float(t.max() - t.min()) * div, 1)))
    h = [Line2D([], [], color=S.NEUTRALS[2], lw=2.4, label="Original glucose"), Line2D([], [], color=S.BLUE, lw=1.1, label="Changed glucose (what the detector sees)"),
         plt.Rectangle((0, 0), 1, 1, facecolor="#fde3d3", edgecolor="#f5b896", hatch="///", lw=0, label="Injected event")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.012), handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.0, w_pad=0.8)
    pd.DataFrame(rows).to_csv(f"{DATA}/fig2_selection.csv", index=False); print("fig2 min font", S.save(fig, f"{OUT}/fig2_injection_examples")); print(pd.DataFrame(rows).to_string())


def fig3():
    T = pd.read_csv("results/final_table.csv", dtype={"operating_point": str})
    T = T[(T.sampling_min == 5) & (T.timeout == 0) & T.operating_point.isin(["0.1", "0.2", "0.3", "0.5"])].copy()
    T.to_csv(f"{DATA}/fig3_rows.csv", index=False)
    M = [("cascade", "FRACT (cascade)", "o", "-", S.BLUE, 2.2), ("stage1_alone", "Stage 1 alone", "s", "--", S.ORANGE, 1.8), ("kalman_chi2", "Kalman + chi-square", "^", "-.", S.NEUTRALS[0], 1.3),
         ("cusum", "CUSUM", "D", ":", S.NEUTRALS[1], 1.3), ("autoencoder_large", "Autoencoder (large)", "v", "-", S.NEUTRALS[2], 1.3), ("autoencoder_small", "Autoencoder (small)", "P", "--", S.NEUTRALS[2], 1.3),
         ("iforest", "Isolation Forest", "X", "-.", S.NEUTRALS[3], 1.3)]
    fig, ax = plt.subplots(figsize=(7.0, 3.8)); h = []
    for m, lab, mk, ls, col, lw in M:
        d = T[T.method == m].sort_values("operating_point"); assert len(d) == 4, m
        ax.errorbar(d.fa_per_day, d.recall60, yerr=[d.recall60 - d.recall60_lo, d.recall60_hi - d.recall60], color=col, ls=ls, lw=lw, marker=mk, ms=6, mfc="white" if m != "cascade" else col, mec=col, mew=1.2,
                    elinewidth=0.8, capsize=2, capthick=0.8, zorder=5 if m == "cascade" else 3); h.append(Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=6, mfc="white" if m != "cascade" else col, mec=col, label=lab))
    c = T[T.method == "cascade"].sort_values("operating_point")
    for r in c.itertuples(): ax.annotate(f"target {r.operating_point}", (r.fa_per_day, r.recall60_hi), (0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Realised false alarms per person per day"); ax.set_ylabel("Event recall within 60 min"); ax.set_xlim(0, 0.62); ax.set_ylim(0, 0.46)
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, handlelength=3.0, labelspacing=0.5)
    print("fig3 min font", S.save(fig, f"{OUT}/fig3_recall_vs_fa")); print(T[["method", "operating_point", "recall60", "recall60_lo", "recall60_hi", "fa_per_day"]].round(3).to_string())


if want("fig2"): fig2()
if want("fig3"): fig3()
