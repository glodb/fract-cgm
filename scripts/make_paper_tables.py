"""Paper-1 main-text tables as CSV (results/tables/paper1/) and as rendered figures (results/figures/paper1/tables/). Every number is read from a file in results/ or src/inject_config.py.
T1 types (src/inject.py + inject_config.py) | T2a datasets, T2b person groups (data/clean/summary.md, data/splits/assignments.parquet, e28 counts, final_table.csv)
T3 main result 5 min (final_table.csv, final_diff.csv) | T4 unseen types (loto_curve_points.csv, loto_curve_pauc.csv) | T5 device cost (results/device/*).
Usage: .venv/bin/python scripts/make_paper_tables.py [t1 t2 t3 t4 t5]"""
import sys, re, os, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src import figstyle as S, protocol as PR, inject_config as C
R = "results"; CSV = f"{R}/tables/paper1"; FIG = f"{R}/figures/paper1/tables"; os.makedirs(CSV, exist_ok=True); os.makedirs(FIG, exist_ok=True)
S.apply()
def want(n): return len(sys.argv) < 2 or n in sys.argv[1:]
LOG = []


def render(stem, title, header, rows, widths, note="", fs=7.2, bold_first=False, W=None):
    """rows: list of lists of str; a row ['§', text] is a section line. widths in inches (sum = table width). Greedy word wrap measured with the renderer."""
    W = sum(widths); fig = plt.figure(figsize=(W + 0.1, 6)); rd = fig.canvas.get_renderer(); pad = 0.05
    def tw(s, bold=False):
        t = fig.text(0, 0, s, fontsize=fs, fontweight="bold" if bold else "normal"); w = t.get_window_extent(rd).width / fig.dpi; t.remove(); return w
    def wrap(s, w, bold=False):
        out = []
        for para in str(s).split("\n"):
            cur = ""
            for word in para.split(" "):
                tryl = (cur + " " + word).strip()
                if tw(tryl, bold) <= w - 2 * pad or not cur: cur = tryl
                else: out.append(cur); cur = word
            out.append(cur)
        return out
    lh = fs * 1.22 / 72
    hdr = [wrap(h, w, True) for h, w in zip(header, widths)]; hh = max(len(x) for x in hdr) * lh + 0.09
    body = []
    for r in rows:
        if r[0] == "§": body.append(("sec", [r[1]], lh + 0.08)); continue
        cells = [wrap(c, w, bold_first and i == 0) for i, (c, w) in enumerate(zip(r, widths))]; body.append(("row", cells, max(len(c) for c in cells) * lh + 0.08))
    nl = wrap(note, W, False) if note else []; Ht = 0.30 + hh + sum(b[2] for b in body) + (len(nl) * lh + 0.15 if nl else 0.04)
    fig.set_size_inches(W + 0.1, Ht); ax = fig.add_axes([0.05 / (W + 0.1), 0, W / (W + 0.1), 1]); ax.set_xlim(0, W); ax.set_ylim(Ht, 0); ax.axis("off")
    ax.text(0, 0.12, title, fontsize=fs + 1.4, fontweight="bold", va="center", color=S.INK)
    y = 0.30; xs = np.concatenate([[0], np.cumsum(widths)])
    ax.add_patch(Rectangle((0, y), W, hh, color="#e9edf2", lw=0))
    for i, h in enumerate(hdr):
        for k, l in enumerate(h): ax.text(xs[i] + pad, y + 0.045 + (k + 0.5) * lh, l, fontsize=fs, fontweight="bold", va="center", color=S.INK)
    y += hh; ax.plot([0, W], [y, y], color=S.INK2, lw=0.8); ax.plot([0, W], [0.30, 0.30], color=S.INK2, lw=0.8)
    for kind, cells, h in body:
        if kind == "sec":
            ax.add_patch(Rectangle((0, y), W, h, color="#f3f3f3", lw=0)); ax.text(pad, y + h / 2, cells[0], fontsize=fs, fontweight="bold", va="center", color=S.INK2)
        else:
            for i, c in enumerate(cells):
                for k, l in enumerate(c): ax.text(xs[i] + pad, y + 0.04 + (k + 0.5) * lh, l, fontsize=fs, va="center", color=S.INK, fontweight="bold" if (bold_first and i == 0) else "normal")
        y += h; ax.plot([0, W], [y, y], color="#d6d6d6", lw=0.5)
    ax.plot([0, W], [y, y], color=S.INK2, lw=0.8)
    for k, l in enumerate(nl): ax.text(0, y + 0.1 + (k + 0.5) * lh, l, fontsize=fs - 0.4, va="center", color=S.INK2)
    mf = S.save(fig, f"{FIG}/{stem}"); LOG.append((stem, mf, Ht))


def save_csv(df, name): df.to_csv(f"{CSV}/{name}.csv", index=False)
def ci(v, lo, hi, d=3): return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
def sgn(v, lo, hi, d=3): return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


# ---------------------------------------------------------------------------------------------------------------- T1
def t1():
    P = C.PISA; f = lambda r: f"{r[0]:g} to {r[1]:g}"
    rows = [
     ("pisa", "fault", "Compression low: rectangular pressure pulse through a first-order filter, G(s) = -P/(1 + tau s); mostly at night; 7.5% of events upward", "Peak depth A = P(1 - exp(-D/tau)); P log-normal (3.17, 0.57), tau gamma (2.35, 4.81 min); reference A median 24 mg/dL", "Pulse D log-normal (3.19, 0.42) min, plus 5 tau recovery", "Facchinetti et al. 2016, Diabetes Technol Ther 18(4):264-272 (Modeling Transient Disconnections and Compression Artifacts of Continuous Glucose Sensors); values taken from a secondary source, to be checked against that paper. Upward share 7.5% is a design choice (Mensh 2013 gives none)"),
     ("frozen", "fault", "Value at the event start repeated", "no change in value", f"{f(C.FROZEN_MIN)} min", "design choice (project spec)"),
     ("dropout", "fault", "Readings set to missing", "no values", f"{f(C.DROPOUT_MIN)} min", "design choice (project spec)"),
     ("noise_spike", "fault", "Either a Gaussian noise burst or 1 to 4 single spikes (half of the events each)", f"noise SD {f(C.NOISE['sd'])} mg/dL; spikes +/- {f(C.NOISE['spike_mag'])} mg/dL", f"{f(C.NOISE['duration_min'])} min", "design choice (project spec)"),
     ("drift", "fault", "Multiplicative offset that grows linearly, up or down", f"{C.DRIFT['frac'][0]*100:g} to {C.DRIFT['frac'][1]*100:g}% of the glucose value at the end", f"{f(C.DRIFT['days'])} days (only the first 60 min are scored)", "design choice (project spec)"),
     ("bias", "attack", "Constant offset added", "+/- 10, 20 or 40 mg/dL", f"{f(C.BIAS['duration_min'])} min", "design choice (project spec)"),
     ("ramp", "attack", "Linearly growing offset, up or down", f"{f(C.RAMP['rate_per_min'])} mg/dL per min", f"{f(C.RAMP['duration_min'])} min", "design choice (project spec)"),
     ("replay", "attack", "An earlier stretch of the true trace sent again", f"copy taken {C.REPLAY['min_lookback_min'][0]/60:g} to {C.REPLAY['min_lookback_min'][1]/60:g} h (plus the stretch length) back", f"{f(C.REPLAY['duration_min'])} min", "design choice (project spec)"),
     ("delay", "attack", "True readings shifted later in time", f"shift {f(C.DELAY['shift_min'])} min", f"{f(C.DELAY['duration_min'])} min", "design choice (project spec)"),
     ("stealthy_meal", "attack", "Small constant offset starting after a meal-like rise (a rise of 30 mg/dL or more within 60 min of the CGM trace; meals are a proxy, not logged meals)", f"+{f(C.STEALTH['bias'])} mg/dL", f"60 to 120 min, starting {f(C.STEALTH['after_meal_min'])} min after the rise", "design choice (project spec)"),
     ("hypo_masking", "attack", "A real low (below 70 mg/dL) shifted up as a whole with ramped edges; the shape is kept", f"lowest point raised to {f(C.HYPO_MASK['raised_to'])} mg/dL", f"length of the low plus {C.HYPO_MASK['margin_min']} min on each side", "design choice (project spec)"),
     ("hypo_masking_naive", "attack", "Readings below the floor clamped to it (flat plateau); looks like a frozen sensor", f"floor {f(C.HYPO_MASK['raised_to'])} mg/dL", f"length of the low plus {C.HYPO_MASK['margin_min']} min on each side", "design choice (project spec)")]
    df = pd.DataFrame(rows, columns=["type", "class", "how_injected", "size", "duration", "source_or_design_choice"]); save_csv(df, "table1_fault_attack_types")
    note = (f"Every event is labelled (person, start, end, class, type, parameters). {int(C.CLEAN_DAY_FRACTION*100)}% of patient-days stay clean; the other {int(100-C.CLEAN_DAY_FRACTION*100)}% get {C.EVENTS_PER_EVENT_DAY[0]} to {C.EVENTS_PER_EVENT_DAY[1]} events. Fixed seeds. "
            "12 versions, 11 distinct types: hypo masking comes in a shape-preserving and a plateau version. Ranges are uniform draws unless stated.")
    render("table1_fault_attack_types", "Table 1. Fault and attack types", ["Type", "Class", "How it is injected", "Size", "Duration", "Source or design choice"], df.values.tolist(), [1.3, 0.5, 1.8, 1.55, 1.15, 1.4], note, fs=6.9, bold_first=True)


# ---------------------------------------------------------------------------------------------------------------- T2
def t2():
    sm = open("data/clean/summary.md").read().split("## Size")[1].split("##")[0]; lines = [l for l in sm.splitlines() if l.startswith("|")][2:]
    DS = []
    for l in lines:
        c = [x.strip() for x in l.strip("|").split("|")]; DS.append(c)
    nm = {"shanghai_t1dm": "ShanghaiT1DM", "shanghai_t2dm": "ShanghaiT2DM", "cgmacros": "CGMacros", "metabonet": "MetaboNet"}
    A = pd.DataFrame([dict(dataset=nm[c[0]], persons=int(c[1]), patient_device_series=int(c[2]), patient_days=int(c[3]), readings=int(c[4]), sampling_min=c[5], pct_missing=float(c[6])) for c in DS])
    A["used_for"] = A.dataset.map({"MetaboNet": "all person groups (main source)", "ShanghaiT1DM": "person groups", "ShanghaiT2DM": "person groups", "CGMacros": "person groups (two CGMs per person)"})
    A["sampling"] = A.sampling_min.map({"5/15": "5 and 15 min", "15": "15 min"})
    a = pd.read_parquet("data/splits/assignments.parquet"); SP = PR.SPLIT
    from src import evalset as ES
    g = lambda role, n, seed, grp: ES.pick_persons_group(a, SP, role, n, seed, grp)
    G = {"TRAIN": ES.pick_persons(a, SP, "train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED), "VAL0": ES.pick_persons(a, SP, "val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED), "FILT": g("train", PR.NN_TRAIN_PER_SOURCE, PR.TRAIN_PICK_SEED, 1),
         "DEV1": g("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED, 1), "DEV2": g("val", PR.NN_VAL_PER_SOURCE, PR.VAL_PICK_SEED, 2), "TEST": ES.pick_persons(a, SP, "test", PR.TEST_PER_SOURCE, PR.TEST_PICK_SEED)}
    ser = a[["dataset", "patient_id", "device", "sampling_min"]].drop_duplicates()
    used = pd.concat(G.values()).drop_duplicates(["dataset", "patient_id"]).groupby("dataset").size(); assert pd.concat(G.values()).duplicated(["dataset", "patient_id"]).sum() == 0     # no person in two groups
    A["persons_used"] = A.dataset.map(lambda d: int(used.get({v: k for k, v in nm.items()}[d], 0)))
    save_csv(A.drop(columns="sampling"), "table2a_datasets")
    use = {"TRAIN": "Stage-1 network, forecaster, baselines and stage-2 models are trained", "VAL0": "Early stopping, alert thresholds, device timeout rule",
           "FILT": "Screener threshold and XGBoost filter are trained (stage-1 scores on these persons are out of sample)", "DEV1": "Filter design chosen among 5 variants; thresholds for the test table set here",
           "DEV2": "Chosen design confirmed once", "TEST": "One locked pass; nothing is chosen on these persons"}
    seeds = {"TRAIN": "100, 101", "VAL0": "200", "FILT": "110, 111", "DEV1": "300", "DEV2": "301", "TEST": "1 to 10"}
    d1 = pd.read_csv(f"{R}/e28_design_counts.csv.gz"); d1 = d1[(d1.model == "cascade__V2p") & (d1.type != "__fa__") & (d1.g == 0)]      # g = threshold-grid index; events are the same for every g
    d2 = pd.read_csv(f"{R}/e28_confirm_counts.csv.gz") if os.path.exists(f"{R}/e28_confirm_counts.csv.gz") else None
    ft = pd.read_csv(f"{R}/final_table.csv", dtype={"operating_point": str}); ft = ft[(ft.timeout == 0) & (ft.operating_point == "0.2") & (ft.method == "cascade")].set_index("sampling_min")
    def ev(gn):
        if gn == "DEV1": return f"{int(d1[d1.rate == 5].n_events.sum()):,} (5 min) + {int(d1[d1.rate == 15].n_events.sum()):,} (15 min)"
        if gn == "DEV2" and d2 is not None:
            x = d2[(d2.model == "cascade__V2p@0.2") & (d2.type != "__fa__")]; return f"{int(x[x.rate == 5].n_events.sum()):,} (5 min) + {int(x[x.rate == 15].n_events.sum()):,} (15 min)"
        if gn == "TEST": return f"{int(ft.loc[5].n_events):,} (5 min) + {int(ft.loc[15].n_events):,} (15 min), 10 seeds pooled"
        return "not tabulated"
    rows = []
    for gn, p in G.items():
        s = ser.merge(p, on=["dataset", "patient_id"]); n5 = s[s.sampling_min == 5].shape[0]; n15 = s[s.sampling_min == 15].shape[0]
        rows.append(dict(group=gn, used_for=use[gn], persons=len(p), series_5min=n5, series_15min=n15, datasets="; ".join(f"{nm[k]} {v}" for k, v in p.groupby("dataset").size().sort_values(ascending=False).items()), events=ev(gn), injection_seeds=seeds[gn]))
    B = pd.DataFrame(rows); save_csv(B, "table2b_person_groups")
    rowsA = [[r.dataset, r.sampling, f"{r.persons:,}", f"{r.persons_used:,}", f"{r.patient_days:,}", f"{r.readings:,}", f"{r.pct_missing:g}", r.used_for] for r in A.itertuples()]
    rowsB = [[r.group, r.used_for, f"{r.persons}", f"{r.series_5min} / {r.series_15min}", r.datasets, r.events, r.injection_seeds] for r in B.itertuples()]
    note = ("Persons are split by person, so no one is in two groups. Series = person-device series (CGMacros has two CGMs per person). Events: injected events, one injection seed for DEV1 and DEV2, ten pooled for TEST; TRAIN, VAL0 and FILT events were not tabulated."
            " TEST is 79 five-minute series from 78 persons, because one person wore two devices (both five-minute); both series are scored and pooled under that person.")
    render("table2_data_and_groups", "Table 2. Data and person groups", ["Dataset", "Sampling", "Persons", "Persons used", "Patient-days", "Readings", "Missing %", "Role"], rowsA, [1.05, 0.85, 0.6, 0.65, 0.8, 1.0, 0.65, 2.1], "Persons used = persons in the six groups of Table 2b (no person is in two groups); the rest of the pool is not used.")
    render("table2b_person_groups", "Table 2b. Person groups and what each is used for", ["Group", "Used for", "Persons", "Series 5 / 15 min", "Datasets (persons)", "Events", "Injection seeds"], rowsB, [0.55, 2.05, 0.55, 0.7, 1.55, 1.1, 0.65], note, bold_first=True)


# ---------------------------------------------------------------------------------------------------------------- T3
def t3():
    T = pd.read_csv(f"{R}/final_table.csv", dtype={"operating_point": str}); D = pd.read_csv(f"{R}/final_diff.csv", dtype={"operating_point": str})
    T = T[(T.sampling_min == 5) & (T.timeout == 0) & T.operating_point.isin(["0.1", "0.2", "0.5"])]; D = D[(D.sampling_min == 5) & (D.timeout == 0) & D.operating_point.isin(["0.1", "0.2", "0.5"])]
    order = [("cascade", "Cascade (stage 1 + filter)"), ("stage1_alone", "Stage 1 alone"), ("kalman_chi2", "Kalman + chi-square"), ("cusum", "CUSUM"), ("iforest", "Isolation Forest"), ("autoencoder_small", "Autoencoder, small"), ("autoencoder_large", "Autoencoder, large")]
    out, rows = [], []
    for m, lab in order:
        r = [lab]
        for op in ("0.1", "0.2", "0.5"):
            x = T[(T.method == m) & (T.operating_point == op)].iloc[0]; r += [ci(x.recall60, x.recall60_lo, x.recall60_hi, 3), f"{x.fa_per_day:.3f}"]
            out.append(dict(method=m, target_fa=float(op), recall60=x.recall60, recall60_lo=x.recall60_lo, recall60_hi=x.recall60_hi, realised_fa_per_day=x.fa_per_day, fa_lo=x.fa_lo, fa_hi=x.fa_hi, n_events=x.n_events, n_persons=x.n_persons))
        rows.append(r)
    save_csv(pd.DataFrame(out), "table3_main_result_5min")
    gout, grows = [], []
    for m, lab in order[1:-1]:      # the large autoencoder is not paired in the locked comparison
        r = [lab]
        for op in ("0.1", "0.2", "0.5"):
            x = D[(D.reference == m) & (D.operating_point == op)]
            if len(x) == 0: r.append("n/a"); continue
            x = x.iloc[0]; r.append(sgn(x.recall60_diff, x.lo, x.hi, 3) + f"\nfalse alarms {x.fa_diff:+.3f}"); gout.append(dict(reference=m, target_fa=float(op), cascade_minus_reference=x.recall60_diff, lo=x.lo, hi=x.hi, fa_diff=x.fa_diff, fa_lo=x.fa_lo, fa_hi=x.fa_hi))
        grows.append(r)
    save_csv(pd.DataFrame(gout), "table3b_cascade_gain_5min")
    n = int(T.n_events.iloc[0]); npers = int(T.n_persons.iloc[0]); fa = T.pivot_table(index="method", columns="operating_point", values="fa_per_day")
    lower = [m for m in ("cusum", "iforest") if all(fa.loc[m, o] < fa.loc["cascade", o] for o in ("0.1", "0.2", "0.5"))]; assert len(lower) == 2
    fa_note = f"CUSUM and Isolation Forest ran at fewer realised false alarms than the cascade at every target (at 0.2: CUSUM {fa.loc['cusum', '0.2']:.3f}, Isolation Forest {fa.loc['iforest', '0.2']:.3f}, cascade {fa.loc['cascade', '0.2']:.3f}), so their gaps are not like for like."
    TH = json.load(open(f"{R}/final_thresholds.json"))["thresholds"]["cusum"]; assert TH["0.1"] == TH["0.2"]
    T1on = pd.read_csv(f"{R}/final_table.csv", dtype={"operating_point": str}); T1on = T1on[(T1on.sampling_min == 5) & (T1on.timeout == 1) & (T1on.method == "cascade") & (T1on.operating_point == "0.2")].iloc[0]
    cusum_note = " CUSUM has the same threshold at the 0.1 and 0.2 targets, so its results are identical."
    drop_note = f" Dropout counts as missed here because the timeout rule is off. With it on, cascade recall is {T1on.recall60:.3f} at {T1on.fa_per_day:.3f} false alarms per patient-day (0.2 target)."
    hdr = ["Method", "Recall at 0.1", "False alarms", "Recall at 0.2", "False alarms", "Recall at 0.5", "False alarms"]
    render("table3_main_result_5min", "Table 3. Main result, 5-min series: recall within 60 min and realised false alarms per patient-day", hdr, rows, [1.7, 1.2, 0.7, 1.2, 0.7, 1.2, 0.7],
           f"Locked test pass, {npers} persons, {n:,} events (10 injection seeds pooled), device timeout off. " + fa_note + cusum_note + drop_note + " Columns are the three false-alarm targets (0.1, 0.2, 0.5 per patient-day); thresholds set on DEV1 persons; recall with 95% patient-bootstrap interval.")
    render("table3b_cascade_gain_5min", "Table 3b. Cascade minus each other method (recall within 60 min, paired patient-bootstrap interval)", ["Cascade minus", "At 0.1", "At 0.2", "At 0.5"], grows, [1.9, 1.6, 1.6, 1.6],
           "The second line of each cell is the cascade's false-alarm difference to that method. " + fa_note + cusum_note + " The large autoencoder is not paired in the locked comparison; its recall is in Table 3. 5-min series, timeout off.")


# ---------------------------------------------------------------------------------------------------------------- T4
def t4():
    P = pd.read_csv(f"{R}/loto_curve_points.csv"); U = pd.read_csv(f"{R}/loto_curve_pauc.csv")
    lab = {"bias": "Bias", "ramp": "Ramp", "replay": "Replay", "delay": "Delay", "stealthy_meal": "Stealthy meal", "pisa": "Compression (pisa)", "frozen": "Frozen", "noise_spike": "Noise spike"}
    spec = [("bias", "held_out", lab["bias"]), ("ramp", "held_out", lab["ramp"]), ("replay", "held_out", lab["replay"]), ("delay", "held_out", lab["delay"]), ("stealthy_meal", "held_out", lab["stealthy_meal"]),
            ("hypo_masking", "held_out", "Hypo masking, both versions removed (all events)"), ("hypo_masking", "held_out:hypo_masking", "- of which: events of the shape-preserving version"), ("hypo_masking", "held_out:hypo_masking_naive", "- of which: events of the plateau version"),
            ("hypo_masking_real_only", "held_out", "Hypo masking, only the shape-preserving version removed"),
            ("pisa", "held_out", lab["pisa"]), ("frozen", "held_out", lab["frozen"]), ("noise_spike", "held_out", lab["noise_spike"])]
    csv, rows = [], []
    for sm in (5, 15):
        for h, part, l in spec:
            p = P[(P.sampling_min == sm) & (P.heldout == h) & (P.part == part)]; u = U[(U.sampling_min == sm) & (U.heldout == h) & (U.part == part)]
            if len(u) == 0: continue
            u = u.iloc[0]; r = dict(sampling_min=sm, heldout=h, part=part, label=l.strip())
            for t in (0.1, 0.2, 0.5):
                x = p[np.isclose(p.target_fa, t)]
                if len(x): x = x.iloc[0]; r.update({f"recall_without_{t}": x.recall_leaveout, f"recall_without_{t}_lo": x.lo_ci_low, f"recall_without_{t}_hi": x.lo_ci_high, f"recall_with_{t}": x.recall_alltypes, f"recall_with_{t}_lo": x.all_ci_low, f"recall_with_{t}_hi": x.all_ci_high, f"diff_{t}": x["diff"], f"diff_{t}_lo": x.diff_ci_low, f"diff_{t}_hi": x.diff_ci_high})
            r.update(pauc_without=u.pauc_leaveout, pauc_without_lo=u.lo_ci_low, pauc_without_hi=u.lo_ci_high, pauc_with=u.pauc_alltypes, pauc_with_lo=u.all_ci_low, pauc_with_hi=u.all_ci_high, pauc_diff=u["diff"], pauc_diff_lo=u.diff_ci_low, pauc_diff_hi=u.diff_ci_high)
            csv.append(r)
            if sm == 5:
                x = p[np.isclose(p.target_fa, 0.2)].iloc[0]
                rows.append([l, ci(x.recall_leaveout, x.lo_ci_low, x.lo_ci_high), ci(x.recall_alltypes, x.all_ci_low, x.all_ci_high), sgn(x["diff"], x.diff_ci_low, x.diff_ci_high),
                             ci(u.pauc_leaveout, u.lo_ci_low, u.lo_ci_high), ci(u.pauc_alltypes, u.all_ci_low, u.all_ci_high), sgn(u["diff"], u.diff_ci_low, u.diff_ci_high)])
    save_csv(pd.DataFrame(csv), "table4_unseen_types")
    hdr = ["Held-out type", "Recall at 0.2 without the type in training", "with the type", "Difference", "Mean recall, 0.05 to 0.5 false alarms, without", "with", "Difference"]
    render("table4_unseen_types", "Table 4. Unseen types, 5-min series: recall with and without each type in training", hdr, rows, [1.7, 1.15, 1.15, 1.25, 1.15, 1.15, 1.25],
           "Both models are read at the same false alarms per patient-day on the test persons (curve comparison; nothing is selected from it). Difference = without minus with, paired patient-bootstrap 95% interval. Dropout and drift are not held out. 15-min rows are in the CSV.", fs=6.9, bold_first=False)


# ---------------------------------------------------------------------------------------------------------------- T5
def t5():
    D = f"{R}/device"; FD = f"{D}/final_device"
    L = pd.read_csv(f"{FD}/latency_summary_final.csv"); E = pd.read_csv(f"{FD}/energy_estimate_final.csv"); Bd = pd.read_csv(f"{D}/bytes_per_day.csv"); q = json.load(open(f"{D}/equivalence_screener.json"))
    Mf = pd.read_csv(f"{FD}/memory_final.csv", index_col=0); cost = lambda k: int(Mf.loc["stage1_16k", k] - Mf.loc["baseline", k]); ram16 = int(Mf.loc["stage1_16k", "static_ram"] - Mf.loc["baseline", "static_ram"]); ram2 = int(Mf.loc["stage1_2k", "static_ram"] - Mf.loc["baseline", "static_ram"])
    model_b = json.load(open(f"{D}/e20_export.json"))["bytes"]; eq = open(f"{D}/equivalence.md").read(); esc = json.load(open(f"{D}/escalation_on_board/comparison.json")); rec = json.load(open(f"{FD}/build_record.json"))
    bit = re.search(r"\| B: rows with a reading \| (\d+) \| ([\d.]+)%", eq); rows, csv = [], []
    def add(sec, qty, val, src, status):
        rows.append([qty, val, status, src]); csv.append(dict(section=sec, quantity=qty, value=val, status=status, source=src))
    def sec(t): rows.append(["§", t])
    def T(mhz, smp, part="total"): return L[(L.cpu_mhz == mhz) & (L.sampling == smp) & (L.part == part)].iloc[0]
    sec(f"One build for the device numbers: escalation firmware, git {rec['git_commit']}, ESP-IDF 5.4, gcc 14.2, escalation step included")
    sec("Latency per window (cycle counter; median / 95th percentile / maximum, microseconds; 3 repeats x 5 passes x 9,696 windows)")
    for mhz in (240, 160, 80):
        a5, a15 = T(mhz, "5 min"), T(mhz, "15 min")
        add("latency", f"{mhz} MHz", f"5-min windows {a5.median_us:.1f} / {a5.p95_us:.1f} / {a5.max_us:.0f};  15-min windows {a15.median_us:.1f} / {a15.p95_us:.1f} / {a15.max_us:.0f}", "latency_summary_final.csv", "measured")
    add("latency", "Range caused by code placement (240 MHz, same model and features)", "87.6 to 103.0 us (median)", "escalation_on_board/LATENCY_CAUSE.md", "measured (padding test)")
    raw = pd.read_csv(f"{FD}/raw/raw_240MHz_rep1.csv"); sent = raw[raw.sent == 1]; s5, s15 = sent[sent.step_min == 5].esc_cycles.median() / 240, sent[sent.step_min == 15].esc_cycles.median() / 240
    add("latency", "Escalation step at 240 MHz: every window / when a window is sent (5 min, 15 min)", f"{T(240, 'all', 'escalation_step').median_us:.2f} us / {s5:.2f} us, {s15:.2f} us", "latency_summary_final.csv", "measured; USB or Bluetooth transfer time not included")
    sec("Memory (stage 1 minus an empty baseline, same build)")
    add("memory", "Flash image of stage 1 (against an empty baseline)", f"{cost('image'):,} B (code +{cost('flash_code'):,}, data +{cost('flash_data_rodata'):,})", "memory_final.csv", "measured (size report)"); add("memory", "Model file (int8)", f"{model_b:,} B", "e20_export.json", "measured")
    add("memory", "Static RAM, 16 KB arena build", f"{ram16:,} B", "memory_final.csv", "measured (size report)"); add("memory", "Static RAM, 2 KB arena build (recommended)", f"{ram2:,} B", "memory_final.csv", "measured (size report)")
    add("memory", "Tensor arena used / stack used (main task, benchmark task)", "1,164 B / 3,224 B, 3,828 B", "final_device/raw/heap_stack_240MHz_rep*.txt", "measured on board (test firmware tasks)")
    sec("Match with the PC (golden set, 5 series)")
    add("match", "Windows compared (with a reading)", f"{q['rows_with_reading']:,}", "equivalence.md", "measured"); add("match", "Bit-exact int8 output / maximum difference", f"{float(bit.group(2)):.2f}% of {int(bit.group(1)):,} windows / 1 int8 step", "equivalence.md", "measured")
    for k, lab in (("stage1_target_0.1", "stage 1 threshold, 0.1 target"), ("stage1_target_0.2", "stage 1 threshold, 0.2 target"), ("stage1_target_0.5", "stage 1 threshold, 0.5 target"), ("screener_THR_S", "screener threshold")):
        add("match", f"Decision flips at {q[k]['threshold']:.3f} ({lab})", f"{q[k]['decision_flips']} of {q['rows_with_reading']:,}", "equivalence_screener.md (from the stored outputs)", "computed from stored board outputs")
    add("match", "Escalation replay over USB: windows sent, board / PC", f"{esc['board_windows']} / {esc['expected_windows_pc']} ({esc['board_bytes']:,} / {esc['expected_bytes_pc']:,} B); 0 missed, 1 extra, 0 lost or damaged", "escalation_on_board/comparison.json", "measured (USB serial, not Bluetooth)")
    sec("Energy per window (datasheet current x measured latency, escalation step included)")
    for mhz in (240, 160, 80):
        lo = E[(E.cpu_mhz == mhz) & (E.sampling == "5 min") & (E.bound == "low")].iloc[0]; hi = E[(E.cpu_mhz == mhz) & (E.sampling == "5 min") & (E.bound == "high")].iloc[0]
        add("energy", f"{mhz} MHz, 5-min windows (low to high)", f"{lo.energy_per_window_uJ:.1f} to {hi.energy_per_window_uJ:.1f} uJ", "energy_estimate_final.csv", "estimate from datasheet currents, not measured")
    e = E[(E.cpu_mhz == 240) & (E.sampling == "5 min")].set_index("bound"); e15 = E[(E.cpu_mhz == 240) & (E.sampling == "15 min")].set_index("bound")
    add("energy", "Compute energy per day at 240 MHz: 288 windows (5 min) / 96 windows (15 min)", f"{e.loc['low'].compute_energy_per_day_mJ:.1f} to {e.loc['high'].compute_energy_per_day_mJ:.1f} mJ / {e15.loc['low'].compute_energy_per_day_mJ:.1f} to {e15.loc['high'].compute_energy_per_day_mJ:.1f} mJ", "energy_estimate_final.csv", "estimate from datasheet currents, not measured")
    sec("Bytes per day (application payload, no BLE link built)")
    for sm in (5, 15):
        b = Bd[(Bd.sampling_min == sm) & Bd.share_basis.str.startswith("mean")].iloc[0]
        add("bytes", f"{sm}-min sampling: every reading (6 B) / escalated windows only (share {b.escalation_share:.3f}) / phone stream (9 B per reading)", f"{int(b.bytes_per_day_every_reading):,} / {int(round(b.bytes_per_day_escalated_only)):,} / {int(b.windows_per_day * 9):,} B", "bytes_per_day.csv; phone_cli/MESSAGE.md", "computed offline")
    b5 = Bd[(Bd.sampling_min == 5) & Bd.share_basis.str.startswith("mean")].iloc[0]; be = b5.bytes_per_day_every_reading / (b5.windows_per_day * b5.escalated_payload_bytes)
    add("bytes", "5-min sampling: flagged-only uses less data only if fewer than this share of windows are flagged", f"{100 * be:.1f}%", "bytes_per_day.csv", "computed offline")
    sec("Phone stage (Redmi Note 14 Pro, MediaTek MT6789, Android 17, arm64 command-line program over USB; locked filter V2 + persistence)")
    PH = [json.load(open(f"{R}/phone/run_{m}_rep{r}/compare_{m}_rep{r}.json")) for m in ("default", "big") for r in (1, 2, 3)]; rg = lambda f: (min(f(c) for c in PH), max(f(c) for c in PH))
    c0 = PH[0]; ops = c0["operating_points"]
    add("phone", "Decisions that differ from the PC, at the 0.1 / 0.2 / 0.3 / 0.5 targets (9,657 rows)", " / ".join(str(ops[k]["rows_different"]) for k in ("0.1", "0.2", "0.3", "0.5")) + " (all extra phone alarms)", "results/phone/PHONE_SUMMARY.md", "measured on phone")
    add("phone", "Board flag against PC float screener at 0.0846", f"{c0['gate_mismatch_rows']} of 9,657 rows", "results/phone/PHONE_SUMMARY.md", "computed")
    tf = rg(lambda c: c["time_flagged_total_us"]["median_us"]); tp = rg(lambda c: c["time_flagged_total_us"]["p95_us"]); tm = rg(lambda c: c["time_flagged_total_us"]["max_us"])
    add("phone", "Time per flagged decision, median / p95 / max (3 repeats, 2 scheduling modes)", f"{tf[0]:.0f}-{tf[1]:.0f} / {tp[0]:.0f}-{tp[1]:.0f} / {tm[0]:.0f}-{tm[1]:,.0f} us", "results/phone/run_*/compare_*.json", "measured on phone")
    ta = rg(lambda c: c["time_per_reading_all_us"]["median_us"]); add("phone", "Time per reading, all readings (filter only on flagged), median", f"{ta[0]:.1f}-{ta[1]:.1f} us", "results/phone/run_*/compare_*.json", "measured on phone")
    hw = rg(lambda c: c["memory_kB"]["VmHWM"][-1]); add("phone", "Peak memory / program / model file", f"{hw[0]}-{hw[1]} kB / 230,744 B / 255,298 B", "results/phone/PHONE_SUMMARY.md", "measured on phone")
    save_csv(pd.DataFrame(csv), "table5_device_cost")
    rows = [r if r[0] == "§" else r[:3] for r in rows]
    render("table5_device_cost", "Table 5. Device cost of stage 1 (ESP32-S3) and the phone stage", ["Quantity", "Value", "Status"], rows, [3.4, 2.1, 1.9],
           "All ESP32-S3 numbers are from one build (escalation firmware, escalation step included). Energy is an ESTIMATE from datasheet currents, not measured; no power meter was used. Bytes per day are computed from payload sizes; escalated-only sends more bytes than every reading at the measured flag rate at 5 min (6-byte format), and the 9-byte phone stream is smaller than escalated-only at 5 min but larger at 15 min. Sending was over USB serial, not Bluetooth. Latency depends on where the code sits in flash (87.6 to 103.0 us at 240 MHz for the same code). Phone clocks were not controlled (no root).")


for n, f in (("t1", t1), ("t2", t2), ("t3", t3), ("t4", t4), ("t5", t5)):
    if want(n): f()
for n, mf, h in LOG: print(f"{n}: smallest text {mf:.1f} pt, height {h:.1f} in")
