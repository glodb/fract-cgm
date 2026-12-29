"""Tables and figures for the curve analysis of the unseen-type test (reads results/loto_curve_counts.csv).
CURVE COMPARISON on test persons: recall at the same false alarms per patient-day for the leave-out model and the all-types model.
Not a threshold-setting rule and nothing is selected from it; the validation-threshold table (results/loto_heldout.csv) is the main result.
Per held-out type and rate: recall at FA = 0.05, 0.1, 0.2, 0.3, 0.5 (interpolated along each model's curve) and the partial AUC
= mean recall over FA in [0.05, 0.5] per day (area under the recall-vs-FA curve over that range divided by its width).
Patient-level bootstrap (2000 draws, same persons weights for both models -> paired differences).
Outputs: results/loto_curve_points.csv, results/loto_curve_pauc.csv, results/figures/loto_curves_{5,15}min.png."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import protocol as PR

C = pd.read_csv("results/loto_curve_counts.csv")
REMOVED = {"bias": ["bias"], "ramp": ["ramp"], "replay": ["replay"], "delay": ["delay"], "stealthy_meal": ["stealthy_meal"],
           "hypo_masking": ["hypo_masking", "hypo_masking_naive"], "hypo_masking_real_only": ["hypo_masking"], "pisa": ["pisa"], "frozen": ["frozen"], "noise_spike": ["noise_spike"]}
PARTS = lambda h: [("held_out", REMOVED[h])] + ([(f"held_out:{t}", [t]) for t in REMOVED[h]] if h == "hypo_masking" else [])
TARGETS = (0.05, 0.1, 0.2, 0.3, 0.5); PGRID = np.linspace(0.05, 0.5, 46); FGRID = np.linspace(0.02, 1.0, 50)
rng = np.random.default_rng(PR.BOOT_SEED); pts, pau = [], []
ci = lambda b: (np.percentile(b, 2.5), np.percentile(b, 97.5))

def tables(g, pids):
    """per-patient arrays (n_pid, G): events, detections per type; FA episodes, days"""
    G = g.g.max() + 1; out = {}
    for t, gt in g.groupby("type"):
        out[t] = (gt.pivot_table(index="pid", columns="g", values="n_events", aggfunc="sum").reindex(pids).fillna(0).to_numpy(), gt.pivot_table(index="pid", columns="g", values="n_det", aggfunc="sum").reindex(pids).fillna(0).to_numpy())
    f = g[g.type == "__fa__"]; e = (f.assign(x=f.n_eps - f.true_eps)).pivot_table(index="pid", columns="g", values="x", aggfunc="sum").reindex(pids).fillna(0).to_numpy(); d = f.pivot_table(index="pid", columns="g", values="days", aggfunc="sum").reindex(pids).fillna(0).to_numpy()
    return out, e, d

def curve(tab, types, w):
    out, e, d = tab; n = sum(out[t][0] for t in types if t in out); k = sum(out[t][1] for t in types if t in out)
    fa = (w @ e) / np.maximum(w @ d, 1e-9); rec = (w @ k) / np.maximum(w @ n, 1)
    o = np.argsort(fa); fa, rec = np.maximum.accumulate(fa[o]), rec[o]; return fa, rec            # FA ascending, recall as measured
def at(fa, rec, x): return np.interp(x, fa, rec)

for rate in (5, 15):
    cr = C[C.rate == rate]; pids = np.array(sorted(cr.pid.unique())); W = rng.multinomial(len(pids), np.ones(len(pids)) / len(pids), size=PR.BOOT_N).astype(float); w1 = np.ones(len(pids))
    tab = {m: tables(cr[cr.model == m], pids) for m in cr.model.unique()}
    curves = {}                                                                                   # for the figure: (heldout, part, model) -> (point curve, band)
    for h in REMOVED:
        if h not in tab: continue
        for part, types in PARTS(h):
            if sum(tab["all_types"][0][t][0].sum() for t in types if t in tab["all_types"][0]) == 0: continue
            res = {}
            for lab, m in (("leaveout", h), ("alltypes", "all_types")):
                p_fa, p_rec = curve(tab[m], types, w1); P = at(p_fa, p_rec, TARGETS); pa = at(p_fa, p_rec, PGRID).mean()
                B = np.empty((len(W), len(TARGETS))); BP = np.empty(len(W)); BF = np.empty((len(W), len(FGRID)))
                for j, w in enumerate(W):
                    fa, rec = curve(tab[m], types, w); B[j] = at(fa, rec, TARGETS); BP[j] = at(fa, rec, PGRID).mean(); BF[j] = at(fa, rec, FGRID)
                res[lab] = (P, B, pa, BP, BF, at(p_fa, p_rec, FGRID))
            for k, tg in enumerate(TARGETS):
                d = res["leaveout"][1][:, k] - res["alltypes"][1][:, k]
                pts.append(dict(sampling_min=rate, heldout=h, part=part, target_fa=tg, recall_leaveout=res["leaveout"][0][k], lo_ci_low=ci(res["leaveout"][1][:, k])[0], lo_ci_high=ci(res["leaveout"][1][:, k])[1],
                                recall_alltypes=res["alltypes"][0][k], all_ci_low=ci(res["alltypes"][1][:, k])[0], all_ci_high=ci(res["alltypes"][1][:, k])[1],
                                diff=res["leaveout"][0][k] - res["alltypes"][0][k], diff_ci_low=ci(d)[0], diff_ci_high=ci(d)[1]))
            d = res["leaveout"][3] - res["alltypes"][3]
            pau.append(dict(sampling_min=rate, heldout=h, part=part, pauc_leaveout=res["leaveout"][2], lo_ci_low=ci(res["leaveout"][3])[0], lo_ci_high=ci(res["leaveout"][3])[1],
                            pauc_alltypes=res["alltypes"][2], all_ci_low=ci(res["alltypes"][3])[0], all_ci_high=ci(res["alltypes"][3])[1], diff=res["leaveout"][2] - res["alltypes"][2], diff_ci_low=ci(d)[0], diff_ci_high=ci(d)[1]))
            curves[(h, part)] = res
    # ------------------------------------------------------------ figure (matplotlib; blue = all-types model, orange = leave-out model; validated palette slots 1-2)
    BLUE, ORANGE, INK, MUTE, GRIDC = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    panels = [(h, part) for h in ["bias", "ramp", "replay", "delay", "stealthy_meal", "hypo_masking", "pisa", "frozen", "noise_spike"] for part in (["held_out:hypo_masking", "held_out:hypo_masking_naive"] if h == "hypo_masking" else ["held_out"]) if (h, part) in curves]
    ncol = 5; nrow = int(np.ceil(len(panels) / ncol)); fig, axs = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.8 * nrow + 0.9), squeeze=False, facecolor="white")
    nice = {"hypo_masking": {"held_out:hypo_masking": "hypo masking (shape-preserving)", "held_out:hypo_masking_naive": "hypo masking (plateau)"}}
    for ax, (h, part) in zip(axs.ravel(), panels):
        res = curves[(h, part)]
        for lab, col, nm in (("alltypes", BLUE, "all-types model"), ("leaveout", ORANGE, "leave-out model")):
            P, B, pa, BP, BF, curvept = res[lab]; lo, hi = np.percentile(BF, [2.5, 97.5], axis=0)
            ax.fill_between(FGRID, lo, hi, color=col, alpha=0.15, lw=0); ax.plot(FGRID, curvept, color=col, lw=2, label=nm)
        for x in (0.3, 0.5): ax.axvline(x, color=MUTE, lw=0.8, ls=":")
        ax.set_title(nice.get(h, {}).get(part, h.replace("_", " ")), fontsize=10, color=INK, loc="left"); ax.set_xlim(0, 1.0); ax.set_ylim(bottom=0)
        ax.grid(color=GRIDC, lw=0.6); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right")]; [ax.spines[s].set_color("#bbbbbb") for s in ("left", "bottom")]; ax.tick_params(colors=MUTE, labelsize=8)
    for ax in axs.ravel()[len(panels):]: ax.axis("off")
    for ax in axs[:, 0]: ax.set_ylabel("recall on the held-out type", fontsize=9, color=MUTE)
    for ax in axs[-1]: ax.set_xlabel("false alarms per patient-day", fontsize=9, color=MUTE)
    h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle(f"Unseen attack types, {rate}-min series: recall vs false alarms (curve comparison on test persons; band = 95% patient bootstrap)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(f"results/figures/loto_curves_{rate}min.png", dpi=150, facecolor="white"); plt.close(fig)
pd.DataFrame(pts).to_csv("results/loto_curve_points.csv", index=False); P = pd.DataFrame(pau); P.to_csv("results/loto_curve_pauc.csv", index=False)
pd.set_option("display.width", 250)
P["leave-out"] = P.pauc_leaveout.round(3).astype(str); P["all-types"] = P.pauc_alltypes.round(3).astype(str); P["diff"] = [f"{d:+.3f} [{l:+.3f},{u:+.3f}]" for d, l, u in zip(P["diff"], P.diff_ci_low, P.diff_ci_high)]
print(P[["sampling_min", "heldout", "part", "leave-out", "all-types", "diff"]].to_string(index=False))
