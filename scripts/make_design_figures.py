"""Paper 1 design figures: system diagram and one flowchart per experiment design. Numbers shown in the system diagram are read from results/ files; the flowcharts
describe the design as written in the repo (e28_locked.json, t1_attack_end_check.md, device/*.md).
Usage: .venv/bin/python scripts/make_design_figures.py [d1 ... d9] -> results/figures/paper1/design/*.{png,pdf}"""
import sys, re, os, json
sys.path.insert(0, ".")
import pandas as pd
from src import figstyle as S
from src.figflow import Flow
from src import stage1_models as M
R = "results"; OUT = f"{R}/figures/paper1/design"; os.makedirs(OUT, exist_ok=True)
def want(n): return len(sys.argv) < 2 or n in sys.argv[1:]
LOG = []


def d1_system():
    FD = f"{R}/device/final_device"; Lt = pd.read_csv(f"{FD}/latency_summary_final.csv"); lat = Lt[(Lt.cpu_mhz == 240) & (Lt.sampling == "5 min") & (Lt.part == "total")].median_us.iloc[0]
    E = pd.read_csv(f"{FD}/energy_estimate_final.csv"); e = E[(E.cpu_mhz == 240) & (E.sampling == "5 min")].set_index("bound").energy_per_window_uJ
    B = pd.read_csv(f"{R}/device/bytes_per_day.csv"); b5 = B[(B.sampling_min == 5) & B.share_basis.str.startswith("mean")].iloc[0]; b15 = B[(B.sampling_min == 15) & B.share_basis.str.startswith("mean")].iloc[0]
    Mf = pd.read_csv(f"{FD}/memory_final.csv", index_col=0); flash = int(Mf.loc["stage1_16k", "image"] - Mf.loc["baseline", "image"]); ram2k = int(Mf.loc["stage1_2k", "static_ram"] - Mf.loc["baseline", "static_ram"])
    model_b = json.load(open(f"{R}/device/e20_export.json"))["bytes"]; params = sum(p.numel() for p in M.TinyMLP(27, 1).parameters()); thr = json.load(open(f"{R}/e28_screener.json"))["THR_S"]
    to = json.load(open(f"{R}/device_timeout.json"))["timeout_min"]; win = int(re.search(r"WINDOW_MIN = (\d+)", open("src/stage2.py").read()).group(1))
    ft = json.load(open(f"{R}/final_thresholds.json"))["thresholds"]["stage1_alone"]
    F = Flow(72, 47)
    # top callouts (where corruption can enter)
    c1 = F.box(1, 39.5, 29, 6.8, "Faults, and attacks before encryption", "sensor faults; compromised sensor firmware\n(if the detector itself is not compromised)", "note", fs=7.2, tfs=7.8)
    c2 = F.box(31.5, 40, 15, 6.5, "Link protected", "assumed; no radio\nattacks simulated", "note", fs=7.0, tfs=7.8)
    c3 = F.box(48, 39.5, 23.5, 6.8, "Attacks after decryption", "phone app or cloud: after the board's\ncheck, so stage 1 cannot see them (limit)", "note", fs=7.0, tfs=7.8)
    # sensor
    s = F.box(1, 17.5, 11.5, 10, "CGM sensor", "one reading\nevery 5 or\n15 min", "data")
    # board
    F.box(15, 8.5, 28, 30.5, "ESP32-S3 board: stage 1, every reading", "", "frame", tfs=8.2)
    b1 = F.box(17, 28.5, 24, 7.2, "Rules and timeout", f"alarm if no reading for\n{to['5']:.0f} min (5-min) / {to['15']:.0f} min (15-min)", "proc", fs=7.0, tfs=7.8)
    b2 = F.box(17, 20.3, 24, 7, "Forecaster (float32 MLP)", "residual = reading minus forecast", "proc", fs=7.0, tfs=7.8)
    b3 = F.box(17, 11.2, 24, 7.9, "int8 classifier", f"27 inputs, {params:,} parameters\nmodel file {model_b:,} B", "model", fs=7.0, tfs=7.8)
    F.arrow(b1["b"], b2["t"]); F.arrow(b2["b"], b3["t"])
    sc = F.box(15, 0.6, 28, 6.8, f"screener: score at least {thr:.3f}", f"flags the window for the phone;\nstage 1 alone alarms at {ft['0.2']:.3f} (0.2 target)", "proc", fs=6.8, tfs=7.6)
    F.arrow((29, 8.5), (29, 7.4))
    # phone
    F.box(54.5, 8.5, 16.5, 30.5, "Phone (tested over USB, no app)", "", "frame", tfs=7.6)
    p1 = F.box(56, 25.5, 13.5, 9.5, "XGBoost filter", "alarm needs two\nconsecutive passes", "model", fs=7.0, tfs=7.6)
    p2 = F.box(56, 10.3, 13.5, 12.4, "Stage 2", "1D-CNN, GRU or\nXGBoost compared:\nnormal, fault or\nattack, and type", "model", fs=6.9, tfs=7.6)
    F.arrow(p1["b"], p2["t"])
    F.arrow(s["r"], (15, 22.5)); F.arrow(sc["r"], (54.5, 22.5), via=((44.8, 4.0), (44.8, 22.5)), label=f"flagged window\n({win // 60} h of readings)\n{int(b5.escalated_payload_bytes)} B at 5 min\n{int(b15.escalated_payload_bytes)} B at 15 min\n{100 * b5.escalation_share:.1f}% / {100 * b15.escalation_share:.1f}%\nof all windows", lx=1.3, ly=3.4, lfs=6.3, lha="left")
    # callout connectors
    for c, x in ((c1, 6.5), (c3, 62)): F.arrow((x, 40.5), (x, 27.5 if c is c1 else 39.0), ls=":", color="#9a9a9a", head=False)
    F.text(15.4, 6.9, "", fs=1)
    # measured cost note
    F.box(49, 0.2, 22, 8.0, "Cost of stage 1 (device)", f"{lat:.1f} µs per window at 240 MHz\nflash {flash / 1000:.1f} kB, RAM {ram2k / 1000:.1f} kB (2 kB arena)\nenergy {e['low']:.0f} to {e['high']:.0f} µJ (datasheet estimate)", "note", fs=6.3, tfs=7.2)
    F.box(1, 0.3, 12.5, 11, "Bytes per day", f"5 min, computed\nevery reading\n{int(b5.bytes_per_day_every_reading):,}\nescalated only\n{int(round(b5.bytes_per_day_escalated_only)):,}", "note", fs=6.8, tfs=7.4)
    mf = F.save(f"{OUT}/fig6_system", "d1"); LOG.append(("fig6_system", mf))


def d1b_system():
    """fig1_system: simplified version of fig6_system (kept). Same style; no device cost, bytes or stage 2 boxes. Only the screener threshold is read from a file."""
    thr = json.load(open(f"{R}/e28_screener.json"))["THR_S"]; params = sum(p.numel() for p in M.TinyMLP(27, 1).parameters()); model_b = json.load(open(f"{R}/device/e20_export.json"))["bytes"]
    to = json.load(open(f"{R}/device_timeout.json"))["timeout_min"]
    F = Flow(71, 55)
    c1 = F.box(0.5, 46, 28, 8, "Faults, and attacks before encryption", "sensor faults; compromised sensor firmware\n(if the detector itself is not compromised)", "note", fs=7.6, tfs=8.0)
    c2 = F.box(30, 46, 16, 8, "Link protected", "assumed; no radio\nattacks simulated", "note", fs=7.6, tfs=8.0)
    c3 = F.box(47.5, 46, 23, 8, "Attacks after decryption", "phone app or cloud: after the\nboard's check, so stage 1\ncannot see them (limit)", "note", fs=7.6, tfs=8.0)
    s = F.box(0.5, 17, 8.5, 10, "CGM sensor", "one reading\nevery 5 or\n15 min", "data", fs=7.6, tfs=8.0)
    F.box(11, 1.2, 32, 43.3, "ESP32-S3 board: stage 1, every reading", "", "frame", tfs=8.2)
    tm = F.box(13.5, 33, 19, 8, "Timeout", f"alarm if no reading for {to['5']:.0f} min\n(5-min data) or {to['15']:.0f} min\n(15-min data)", "proc", fs=7.6, tfs=8.0)
    al = F.box(35.5, 34.5, 6.5, 5.0, "Alarm", "", "test", tfs=8.0)
    F.arrow(tm["r"], al["l"], z=4)
    b1 = F.box(13.5, 21.5, 16, 10, "Rules and window\nstatistics", "7 rule inputs and 16 values\nfrom the last 2 h (mean, SD,\nmin, max, slope and others)", "proc", fs=7.4, tfs=8.0)
    b2 = F.box(13.5, 10.5, 16, 8.5, "Forecaster", "4 inputs\nfloat32 MLP: residual\n= reading minus forecast", "proc", fs=7.4, tfs=8.0)
    b3 = F.box(32, 16.5, 10.5, 10.5, "int8 classifier", f"27 inputs,\n{params:,}\nparameters\nmodel {model_b:,} B", "model", fs=7.4, tfs=8.0)
    F.arrow(b1["r"], (32, 24.5), via=((30.75, b1["r"][1]), (30.75, 24.5)), z=4)
    F.arrow(b2["r"], (32, 18.8), via=((30.75, b2["r"][1]), (30.75, 18.8)), z=4)
    sc = F.box(13.5, 2.3, 28.5, 6.4, "Screening", f"score at least {thr:.3f}, marks the reading\nas suspicious", "proc", fs=7.6, tfs=8.0)
    F.arrow((37.25, 16.5), (37.25, 8.8), z=4)
    F.box(54, 1.2, 16, 43.3, "Phone: second check", "", "frame", tfs=8.0)
    p1 = F.box(55.5, 21, 13, 13, "XGBoost filter", "checks flagged\nreadings, uses\nabout 26 h of\nreadings", "model", fs=7.6, tfs=8.0)
    p2 = F.box(55.5, 7, 13, 6.5, "Alarm: two\nreadings in a\nrow pass", "", "test", tfs=7.8)
    F.arrow(p1["b"], p2["t"], z=4)
    yin = p1["l"][1]
    F.arrow(s["r"], (11, 22), z=4); F.arrow(sc["r"], (55.5, yin), via=((44.2, sc["r"][1]), (44.2, yin)), z=4)
    F.text(44.9, 15, "every reading,\nwith a flag", fs=7.6)
    F.arrow((44.2, 46), (44.2, yin), ls=":", color="#9a9a9a", head=False)
    F.arrow((4.75, 46), (4.75, 27.1), ls=":", color="#9a9a9a", head=False)
    F.arrow((62, 46), (62, 44.5), ls=":", color="#9a9a9a", head=False)
    mf = F.save(f"{OUT}/fig1_system", "d1b"); LOG.append(("fig1_system", mf))


def d2_pipeline():
    F = Flow(72, 24)
    xs = [1, 15, 29, 43, 57]; w = 13.2
    b = [F.box(xs[0], 9, w, 12, "Public datasets", "MetaboNet\nShanghaiT1DM/T2DM\nCGMacros\nraw files never edited", "data"),
         F.box(xs[1], 9, w, 12, "Cleaning", "each set at its own rate\nmmol/L to mg/dL\ndays under 70% coverage\ndropped; gaps kept", "proc", fs=6.9),
         F.box(xs[2], 9, w, 12, "Injection library", "5 fault + 7 attack versions\n(11 types: hypo masking\nin 2 versions); 70% of\ndays clean; seeded", "proc", fs=6.9),
         F.box(xs[3], 9, w, 12, "Person-level split", "no person in two\ngroups: TRAIN, VAL,\nFILT, DEV, TEST\n(see next figure)", "proc", fs=6.9),
         F.box(xs[4], 9, 14, 12, "Metrics", "60-min event recall\nat 0.1 to 0.5 false\nalarms per patient-day\npatient-bootstrap CI", "test", fs=6.9)]
    for a, c in zip(b[:-1], b[1:]): F.arrow(a["r"], c["l"])
    F.box(1, 0.5, 70, 7.6, "", "5-min and 15-min series are evaluated separately. Native 15-min persons are real 15-min sensors, as recorded.\nCross-validation also uses\nevaluation-only 15-min copies of 5-min series (every 3rd reading, no interpolation), reported separately as ds15, never mixed with native 15-min.", "note", fs=7.2)
    mf = F.save(f"{OUT}/fig7_data_pipeline", "d2"); LOG.append(("fig7_data_pipeline", mf))


def d3_groups():
    lk = json.load(open(f"{R}/e28_locked.json")); nvar = lk["variants_tried"]; tl = json.load(open(f"{R}/test_pass_lock.json"))
    F = Flow(72, 40)
    F.text(1, 38.2, "Each person group has one purpose; two locks come before the test", bold=True, fs=8.0)
    t = F.box(1, 27, 22, 8.5, "TRAIN", "stage 1 network, forecaster,\nbaselines, stage 2", "model", fs=6.9)
    v = F.box(25, 27, 22, 8.5, "VAL0", "early stopping, thresholds,\ntimeout rule", "proc", fs=6.9)
    f = F.box(49, 27, 22, 8.5, "FILT", "screener threshold,\nfilter training", "model", fs=6.9)
    F.arrow(t["r"], v["l"]); F.arrow(v["r"], f["l"])
    xs = [1, 15, 29, 43, 57]; w = 13
    d1 = F.box(xs[0], 11, w, 10.5, "DEV1", f"filter design:\n{nvar} variants\ntried, one chosen", "proc", fs=6.8)
    l1 = F.box(xs[1], 11, w, 10.5, "Design lock", "filter design and\nthresholds fixed\nbefore DEV2", "proc", fs=6.8)
    d2 = F.box(xs[2], 11, w, 10.5, "DEV2", "chosen design\nconfirmed once", "proc", fs=6.8)
    l2 = F.box(xs[3], 11, w, 10.5, "Test lock", "code and settings\nhashed before\nthe test pass", "proc", fs=6.6)
    te = F.box(xs[4], 11, 14, 10.5, "TEST", "final locked pass,\n10 seeds;\nno retuning", "test", fs=6.8)
    F.arrow(f["b"], d1["t"], via=((60, 24.5), (xs[0] + w / 2, 24.5)))
    for a_, b_ in ((d1, l1), (l1, d2), (d2, l2), (l2, te)): F.arrow(a_["r"], b_["l"])
    F.box(1, 1, 70, 7, "", "Persons are split by person, so no one appears in two groups. Nothing on TEST was used to choose a design.", "note", fs=7.0)
    mf = F.save(f"{OUT}/fig8_person_groups_lock", "d3"); LOG.append(("fig8_person_groups_lock", mf))


def d4_unseen():
    F = Flow(72, 30)
    a = F.box(1, 9.5, 16, 16, "For each held-\nout type T", "6 attack types and\n3 fault types: bias,\nramp, replay, delay,\nstealthy meal, hypo\nmasking, compression,\nfrozen, noise spike", "data", fs=6.9)
    m1 = F.box(20, 17, 17, 8, "Model A", "stage 1 trained on\nall types", "model", fs=7.0)
    m2 = F.box(20, 7, 17, 8, "Model B", "stage 1 trained\nwithout type T", "model", fs=7.0)
    th = F.box(41, 12, 14, 11, "Equal false\nalarms", "both models read\nat the same false\nalarms per day", "proc", fs=6.7)
    ev = F.box(59, 12, 12, 11, "Recall on T", "events of the\ntest persons\n(curve)", "test", fs=6.9)
    F.arrow(a["r"], m1["l"], via=((18, 17.5), )) if False else None
    F.arrow((17, 19), (20, 21)); F.arrow((17, 16), (20, 11)); F.arrow(m1["r"], (41, 19)); F.arrow(m2["r"], (41, 16)); F.arrow(th["r"], ev["l"])
    F.box(1, 0.6, 70, 6.0, "", "Output: recall of A against B on the held-out type at equal false alarms, paired patient-bootstrap interval. Dropout and drift are not held out.\nHypo masking: both versions removed, or only the shape-preserving one. Thresholds set on validation persons (0.3, 0.5 per day) are in the supplement.", "note", fs=7.0)
    mf = F.save(f"{OUT}/fig9_unseen_types", "d4"); LOG.append(("fig9_unseen_types", mf))


def d5_cv():
    F = Flow(72, 32)
    F.text(1, 30, "Consistency check; includes the TEST persons: 5 folds by person (fold 0 = the TEST persons)", bold=True, fs=8.0)
    xs = [1 + i * 8.2 for i in range(5)]
    for i, x in enumerate(xs): F.box(x, 22.5, 7.4, 5, f"Fold {i}", "", "test" if i == 2 else "data", tfs=7.4)
    F.text(1, 20.3, "Example: fold 2 is held out; the same is repeated for every fold", fs=6.9, color=S.INK2)
    tr = F.box(1, 9, 20, 9, "Train", "stage 1 trained on the\nother four folds; thresholds\nfrom validation persons", "model", fs=6.9)
    te = F.box(25, 9, 20, 9, "Test", "the held-out fold, while\nits persons are unseen", "test", fs=6.9)
    po = F.box(49, 9, 22, 9, "Pool", "stage 1, baselines and\ncombined versions; pooled\nand per-fold tables, CI", "proc", fs=6.9)
    F.arrow(tr["r"], te["l"]); F.arrow(te["r"], po["l"])
    F.box(1, 0.4, 70, 8.0, "", "The TEST persons are fold 0 and training persons in folds 1 to 4, so this is not independent of the test.\nNative 15-min persons are scored as they are. Evaluation-only 15-min copies of the 5-min series (every 3rd reading, ds15)\nare a separate group, never mixed with native 15-min; the models are not retrained at 15 min.", "note", fs=7.0)
    mf = F.save(f"{OUT}/fig10_cross_validation", "d5"); LOG.append(("fig10_cross_validation", mf))


def d6_stage2():
    S2 = pd.read_csv(f"{R}/stage2_fair_summary.csv"); models = [m for m in ("cnn", "gru", "xgb") if m in set(S2.model)]; nse = int(S2[(S2.model == "cnn") & (S2.rate == 5)].n_seeds.max())
    F = Flow(72, 30)
    w = F.box(1, 12, 14, 11, "Windows", "6-hour windows of\nthe test persons,\nevery reading", "data", fs=6.9)
    mo = F.box(19, 12, 20, 11, "Stage 2 models", f"{', '.join(m.upper() if m != 'cnn' else '1D-CNN' for m in models)}\nsettings tuned on\nvalidation persons;\n{nse} seeds at 5 min", "model", fs=6.9)
    sc = F.box(43, 17, 14, 7, "Score all windows", "", "proc", tfs=7.2)
    es = F.box(43, 7.5, 14, 7.5, "Score only the\nwindows stage 1\nescalates", "", "proc", tfs=7.0)
    out = F.box(61, 12, 10, 11, "Output", "normal, fault\nor attack,\nand type", "test", fs=6.9)
    F.arrow(w["r"], mo["l"]); F.arrow(mo["r"], sc["l"], via=((41, 17.5), (41, 20.5))); F.arrow(mo["r"], es["l"], via=((41, 17.5), (41, 11.2))); F.arrow(sc["r"], out["l"], via=((59, 20.5), (59, 17.5))); F.arrow(es["r"], out["l"], via=((59, 11.2), (59, 17.5)))
    F.box(1, 0.4, 70, 6.6, "", "Escalation by stage-1 score or by uncertainty at 10, 20 and 30% of windows. \nDrift windows are left out of training and model selection (scored separately at test).\nMetrics: recall of anomalies, type accuracy, class accuracy, with patient-bootstrap CI.", "note", fs=7.0)
    mf = F.save(f"{OUT}/fig11_stage2_comparison", "d6"); LOG.append(("fig11_stage2_comparison", mf))


def d7_device():
    q = json.load(open(f"{R}/device/equivalence_screener.json")); n = q["rows_with_reading"]; t1, t2, t5, fs_ = q["stage1_target_0.1"], q["stage1_target_0.2"], q["stage1_target_0.5"], q["screener_THR_S"]
    F = Flow(72, 34)
    g = F.box(1, 14, 13, 14, "Golden set", "5 series,\n9,696 windows", "data", fs=6.8)
    pc = F.box(18, 22, 16, 7.5, "PC reference", "TFLite int8\ninterpreter", "proc", fs=6.9)
    bd = F.box(18, 11.5, 16, 8, "ESP32-S3 board", "same windows,\nraw serial log", "model", fs=6.9)
    eq = F.box(34, 11, 20, 20, "Equivalence", f"max difference 1 int8 step;\ndecision flips of {n:,}:\n{t1['decision_flips']} at {t1['threshold']:.3f} (0.1 target)\n{t2['decision_flips']} at {t2['threshold']:.3f} (0.2 target)\n{t5['decision_flips']} at {t5['threshold']:.3f} (0.5 target)\n{fs_['decision_flips']} at the {fs_['threshold']:.3f} screener", "test", fs=6.6, tfs=7.6)
    F.arrow(g["r"], pc["l"], via=((16, 21), (16, 25.7))); F.arrow(g["r"], bd["l"], via=((16, 21), (16, 15.5))); F.arrow(pc["r"], eq["l"], via=((35, 25.7), (35, 22))); F.arrow(bd["r"], eq["l"], via=((35, 15.5), (35, 22)))
    m1 = F.box(56, 25, 15, 8, "Latency", "one build, cycle counter,\n3 repeats x 5 passes,\n80, 160, 240 MHz", "proc", fs=6.6, tfs=7.6)
    m2 = F.box(56, 15.5, 15, 8, "Memory", "size reports vs empty\nbaseline; heap and stack", "proc", fs=6.6, tfs=7.6)
    m3 = F.box(56, 6, 15, 8, "Energy, bytes/day", "datasheet estimate;\ncomputed offline", "note", fs=6.6, tfs=7.6)
    F.arrow(eq["r"], m1["l"], via=((55, 22), (55, 29))); F.arrow(eq["r"], m2["l"], via=((55, 22), (55, 19.5))); F.arrow(eq["r"], m3["l"], via=((55, 22), (55, 10)))
    F.box(1, 1, 52, 8, "", "Energy is an estimate from datasheet currents, not measured. Bytes per day are computed.\nEscalation replay and the phone stage ran over USB; no BLE link was built.", "note", fs=6.9)
    mf = F.save(f"{OUT}/fig12_device_experiment", "d7"); LOG.append(("fig12_device_experiment", mf))


def d9_end():
    F = Flow(72, 30)
    a = F.box(1, 14, 15, 11, "How each event\nends", "read from the\ninjection code", "data", fs=6.7)
    b = F.box(20, 14, 16, 11, "DEV1 persons", "locked stage 1 and\nE28 thresholds; no\ntest persons, no\nretraining", "proc", fs=6.7)
    c1 = F.box(40, 22, 31, 6, "Current rule", "alarm until 30 min after the event end, at most 60 min from event start", "proc", fs=6.7, tfs=7.4)
    c2 = F.box(40, 14.5, 31, 6, "Up to the last manipulated reading", "no credit for alarms after the end", "proc", fs=6.7, tfs=7.4)
    c3 = F.box(40, 7, 31, 6, "Strictly before the last reading", "sensitivity check", "proc", fs=6.7, tfs=7.4)
    F.arrow(a["r"], b["l"]); F.arrow(b["r"], c1["l"], via=((38, 19.5), (38, 25))); F.arrow(b["r"], c2["l"], via=((38, 19.5), (38, 17.5))); F.arrow(b["r"], c3["l"], via=((38, 19.5), (38, 10)))
    F.box(1, 1, 70, 4.6, "", "Reported: recall per type under each rule, share of true alarms that start after the end, false alarms per day without the 30-min grace.", "test", fs=7.0)
    mf = F.save(f"{OUT}/fig14_attack_end_check", "d9"); LOG.append(("fig14_attack_end_check", mf))


for n, f in (("d1", d1_system), ("d1b", d1b_system), ("d2", d2_pipeline), ("d3", d3_groups), ("d4", d4_unseen), ("d5", d5_cv), ("d6", d6_stage2), ("d7", d7_device), ("d9", d9_end)):
    if want(n): f()
for n, mf in LOG: print(f"{n}: smallest text {mf:.1f} pt")
