"""E27 summary (validation persons only). Recall (alarm within 60 min) vs false alarms per patient-day for cascade variants, stage 1 alone and Kalman + chi-square.
Recall at FA 0.3 and 0.5 per day read off each curve by interpolation (NaN if the curve does not reach that FA level); patient-level bootstrap (2000 draws, same person weights for all models)
for CIs and paired differences. Outputs results/e27_{recall_at_fa,diff,per_type,filter_removal,rel_gain}.csv, results/e27_variant_log.csv, results/figures/e27_cascade_{5,15}min.png."""
import sys, json, os
sys.path.insert(0, ".")
TAG = os.environ.get("E27_TAG", "noclock")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import protocol as PR
C = pd.read_csv(f"results/e27_{TAG}_counts.csv.gz"); sc = json.load(open(f"results/e27_{TAG}_screeners.json"))
TG = (0.3, 0.5); rng = np.random.default_rng(PR.BOOT_SEED); NB = PR.BOOT_N
NOT_EVENT = {"__fa__"}; GROUPS = {"ALL": None, "ALL_ex_dropout_drift": lambda t: t not in ("dropout", "drift")}
def tabs(g, pids):
    out = {}
    for t, gt in g.groupby("type"):
        if t in NOT_EVENT: continue
        out[t] = tuple(gt.pivot_table(index="pid", columns="g", values=v, aggfunc="sum").reindex(pids).fillna(0).to_numpy() for v in ("n_events", "n_det"))
    f = g[g.type == "__fa__"]; e = (f.n_eps - f.true_eps).to_frame("x").assign(pid=f.pid, g=f.g).pivot_table(index="pid", columns="g", values="x", aggfunc="sum").reindex(pids).fillna(0).to_numpy()
    d = f.pivot_table(index="pid", columns="g", values="days", aggfunc="sum").reindex(pids).fillna(0).to_numpy(); r = f.pivot_table(index="pid", columns="g", values="n_alarm_rows", aggfunc="sum").reindex(pids).fillna(0).to_numpy()
    return out, e, d, r
def curve(tab, w, types=None):
    out, e, d, _ = tab; ts = [t for t in out if (types is None or t in types)]
    n = sum(out[t][0] for t in ts); k = sum(out[t][1] for t in ts); fa = (w @ e) / np.maximum(w @ d, 1e-9); rec = (w @ k) / np.maximum(w @ n, 1)
    o = np.argsort(fa, kind="stable"); return fa[o], rec[o]
def at(fa, rec, x):
    return float(np.interp(x, fa, rec)) if fa.min() <= x <= fa.max() else np.nan
ci = lambda b: (np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5))
rows, drows, trows, rrows, vrows = [], [], [], [], []; CURVES = {}
for rate in (5, 15):
    cr = C[C.rate == rate]; pids = np.array(sorted(cr.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=NB).astype(float); w1 = np.ones(len(pids))
    T = {m: tabs(cr[cr.model == m], pids) for m in cr.model.unique()}; models = [m for m in T if m != "rules_only"]
    B = {}
    for m in models:
        for gname, fn in GROUPS.items():
            types = None if fn is None else {t for t in T[m][0] if fn(t)}
            pt = {x: at(*curve(T[m], w1, types), x) for x in TG}; bt = {x: np.array([at(*curve(T[m], w, types), x) for w in W]) for x in TG}; B[(m, gname)] = bt
            for x in TG: rows.append(dict(sampling_min=rate, model=m, group=gname, target_fa=x, recall=pt[x], ci_low=ci(bt[x])[0], ci_high=ci(bt[x])[1]))
    ro = T["rules_only"]; n = sum(v[0].sum() for v in ro[0].values()); k = sum(v[1].sum() for v in ro[0].values()); rows.append(dict(sampling_min=rate, model="rules_only", group="ALL", target_fa=np.nan, recall=k / n, ci_low=np.nan, ci_high=np.nan, fa=float(ro[1].sum() / ro[2].sum())))
    for m in models:
        if not m.startswith("cascade"): continue
        for ref in ("stage1_alone", "kalman_chi2"):
            for gname in GROUPS:
                for x in TG:
                    d = B[(m, gname)][x] - B[(ref, gname)][x]; p = rows_ = None
                    pt = [r for r in rows if r["sampling_min"] == rate and r["model"] == m and r["group"] == gname and r["target_fa"] == x][0]["recall"] - [r for r in rows if r["sampling_min"] == rate and r["model"] == ref and r["group"] == gname and r["target_fa"] == x][0]["recall"]
                    drows.append(dict(sampling_min=rate, model=m, reference=ref, group=gname, target_fa=x, diff=pt, ci_low=ci(d)[0], ci_high=ci(d)[1]))
        # patient-relative gain (full minus no_rel)
        if m.endswith("__full"):
            m2 = m.replace("__full", "__no_rel")
            for x in TG:
                d = B[(m, "ALL")][x] - B[(m2, "ALL")][x]; pt = [r for r in rows if r["sampling_min"] == rate and r["model"] == m and r["group"] == "ALL" and r["target_fa"] == x][0]["recall"] - [r for r in rows if r["sampling_min"] == rate and r["model"] == m2 and r["group"] == "ALL" and r["target_fa"] == x][0]["recall"]
                rrows.append(dict(sampling_min=rate, screener=m.split("__")[1], target_fa=x, diff=pt, ci_low=ci(d)[0], ci_high=ci(d)[1]))
    # per type at FA 0.5 and filter removal at the operating point
    for m in models:
        for t in T[m][0]: trows.append(dict(sampling_min=rate, model=m, type=t, recall_at_fa_0_5=at(*curve(T[m], w1, {t}), 0.5), n_events=int(T[m][0][t][0][:, 0].sum())))
    for m in [m for m in models if m.startswith("cascade")]:
        fa, _ = curve(T[m], w1); g0 = 0; e = T[m]; allrows = e[3][:, 0].sum()
        j = int(np.argmin(np.abs(fa[np.argsort(np.argsort((e[1].sum(0)) / np.maximum(e[2].sum(0), 1e-9)))] * 0 + ((e[1].sum(0)) / np.maximum(e[2].sum(0), 1e-9)) - 0.5)))   # curve index closest to 0.5 FA/day
        vrows.append(dict(sampling_min=rate, model=m, fa_at_op=float(e[1].sum(0)[j] / e[2].sum(0)[j]), alarm_rows_screener=int(allrows), alarm_rows_after_filter=int(e[3][:, j].sum()), share_rows_removed=float(1 - e[3][:, j].sum() / max(allrows, 1))))
    CURVES[rate] = (T, models, w1)
Rr = pd.DataFrame(rows); Rr.to_csv(f"results/e27_{TAG}_recall_at_fa.csv", index=False); pd.DataFrame(drows).to_csv(f"results/e27_{TAG}_diff.csv", index=False); pd.DataFrame(trows).to_csv(f"results/e27_{TAG}_per_type.csv", index=False)
pd.DataFrame(rrows).to_csv(f"results/e27_{TAG}_rel_gain.csv", index=False); pd.DataFrame(vrows).to_csv(f"results/e27_{TAG}_filter_removal.csv", index=False)
# variant log (every variant tried, validation result, all rates)
vl = []
for r in Rr[(Rr.group == "ALL") & Rr.model.str.startswith("cascade")].itertuples():
    pass
V = Rr[(Rr.group == "ALL") & Rr.model.str.startswith("cascade")].pivot_table(index=["model", "sampling_min"], columns="target_fa", values="recall").reset_index()
V.columns = ["variant", "sampling_min", "val_recall_at_fa_0.3", "val_recall_at_fa_0.5"]; V["experiment"] = "E27"; V["settings"] = "screener+filter; XGB depth4 500 trees; no clock features; features per variant name"; V["date"] = "2026-12-21"
V["screener_train_thr"] = [sc[v.split("__")[1]]["thr"] for v in V.variant]; V.to_csv(f"results/e27_{TAG}_variant_log.csv", index=False)
pd.set_option("display.width", 250)
P = Rr[Rr.group == "ALL"].copy(); P["v"] = [f"{a:.3f} [{b:.3f},{c:.3f}]" for a, b, c in zip(P.recall, P.ci_low, P.ci_high)]
for rate in (5, 15): print(f"\n=== {rate} min: recall (ALL events) at FA/day, validation persons"); print(P[P.sampling_min == rate].pivot_table(index="model", columns="target_fa", values="v", aggfunc="first").to_string())
D = pd.DataFrame(drows); D = D[D.group == "ALL"]; D["v"] = [f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(D["diff"], D.ci_low, D.ci_high)]
for rate in (5, 15): print(f"\n=== {rate} min: cascade minus reference"); print(D[D.sampling_min == rate].pivot_table(index="model", columns=["reference", "target_fa"], values="v", aggfunc="first").to_string())
print("\nscreener alone on validation (recall, FA/day):"); print(Rr[Rr.model == "rules_only"][["sampling_min", "recall", "fa"]].round(3).to_string(index=False))
print("\nfilter removal at ~0.5 FA/day:"); print(pd.DataFrame(vrows).round(3).to_string(index=False)); print("\npatient-relative gain (full - no_rel):"); print(pd.DataFrame(rrows).round(3).to_string(index=False))
# figure: best cascade (by validation recall at FA 0.5, pooled over rates is not used: per rate) vs stage 1 alone and Kalman
BLUE, ORANGE, INK, MUTE = "#257de0", "#f47230", "#191919", "#666666"
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="white")
for ax, rate in zip(axs, (5, 15)):
    T, models, w1 = CURVES[rate]; casc = [m for m in models if m.startswith("cascade__") and m.endswith("__full")]
    bestm = max(casc, key=lambda m: np.nan_to_num(at(*curve(T[m], w1), 0.5), nan=-1)); bn = bestm.replace("__full", "__no_rel")
    for m, col, ls, lab in ((bestm, BLUE, "-", f"cascade, {bestm.split('__')[1]} screener + filter (with patient-relative)"), (bn, ORANGE, "-", "same, without patient-relative features"), ("stage1_alone", INK, "-", "stage 1 alone"), ("kalman_chi2", MUTE, "--", "Kalman + chi-square"), ("cusum", "#999999", ":", "CUSUM")):
        fa, rec = curve(T[m], w1); ax.plot(fa, rec, color=col, ls=ls, lw=2, label=lab)
    ro = [r for r in rows if r["model"] == "rules_only" and r["sampling_min"] == rate][0]; ax.plot([ro["fa"]], [ro["recall"]], "s", color=INK, ms=7, label="rules only (screener a)")
    for x in TG: ax.axvline(x, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xlim(0, 3); ax.set_ylim(0, 0.8); ax.set_title(f"{rate}-min series (validation persons)", fontsize=11, color=INK, loc="left"); ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.tick_params(colors=MUTE); ax.set_xlabel("false alarms per patient-day", color=MUTE); ax.set_ylabel("event recall (alarm within 60 min)", color=MUTE)
axs[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
fig.suptitle("E27: screener + stage-2 filter vs stage 1 alone (validation persons only; test persons untouched)", fontsize=11, color=INK, x=0.01, ha="left"); fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"results/figures/e27_{TAG}_cascade.png", dpi=150, facecolor="white")
