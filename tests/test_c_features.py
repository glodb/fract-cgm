"""Device plan Step 3: the C feature pipeline (firmware/main/features.c, built with gcc on the PC) against the Python features on the golden set.
Needs data/interim/golden/golden_py.npz + golden_int8.npz (scripts/make_golden.py, scripts/make_golden_int8.py). Writes results/device/c_features_check.md."""
import json, subprocess, pathlib, numpy as np, pytest
R = pathlib.Path(__file__).resolve().parents[1]; GP, GI = R / "data/interim/golden/golden_py.npz", R / "data/interim/golden/golden_int8.npz"
pytestmark = pytest.mark.skipif(not (GP.exists() and GI.exists()), reason="golden files not built: they hold stored readings and trained weights, neither is shipped. Train the models (README, section Training the models again), then run scripts/build_stored_inputs.sh")
def run_c():
    exe = R / "data/interim/golden/test_features"
    subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-o", str(exe), str(R / "firmware/test/test_features.c"), str(R / "firmware/main/features.c"), "-lm"], check=True)
    meta = json.load(open(R / "results/device/e20_export.json")); out = R / "data/interim/golden/golden_c.bin"
    subprocess.run([str(exe), str(R / "firmware/data/golden_raw.bin"), str(out), repr(meta["input_scale"]), str(meta["input_zero_point"])], check=True)
    b = np.fromfile(out, np.uint8); G = np.load(GP); n = sum(len(G[f"s{k}_t"]) for k in range(int(G["n_series"]))); rec = 27 * 4 * 2 + 27 + 1
    assert len(b) == n * rec; b = b.reshape(n, rec)
    raw = np.frombuffer(b[:, :108].tobytes(), np.float32).reshape(n, 27); sc = np.frombuffer(b[:, 108:216].tobytes(), np.float32).reshape(n, 27)
    return raw, sc, b[:, 216:243].copy().view(np.int8), b[:, 243]
def test_c_matches_python():
    G, I = np.load(GP), np.load(GI); cols = list(G["cols"]); ns = int(G["n_series"])
    Xp = np.concatenate([G[f"s{k}_X"] for k in range(ns)]); Sp = np.concatenate([G[f"s{k}_Xs"] for k in range(ns)])
    Qp = np.concatenate([I[f"s{k}_qin"] for k in range(ns)]); Tp = np.concatenate([G[f"s{k}_to"] for k in range(ns)])
    sid = np.concatenate([np.full(len(G[f"s{k}_t"]), k) for k in range(ns)]); rid = np.concatenate([np.arange(len(G[f"s{k}_t"])) for k in range(ns)])
    raw, sc, q, to = run_c()
    lines = ["# C features vs Python features on the golden set", "", f"Rows {len(Xp)} in {ns} series. Float32 C (gcc, -O2, no FMA contraction) against float64 pandas.", "",
             "| feature | max abs err | max rel err | rows with NaN mismatch |", "|---|---|---|---|"]
    bad_nan = 0
    for j, c in enumerate(cols):
        a, b_ = Xp[:, j], raw[:, j].astype(np.float64); nanm = np.isnan(a) != np.isnan(b_); both = ~np.isnan(a) & ~np.isnan(b_)
        ae = np.abs(a[both] - b_[both]).max() if both.any() else 0.0; re = (np.abs(a[both] - b_[both]) / np.maximum(np.abs(a[both]), 1e-6)).max() if both.any() else 0.0
        lines.append(f"| {c} | {ae:.3g} | {re:.3g} | {int(nanm.sum())} |"); bad_nan += int(nanm.sum())
    ex = (q == Qp).all(1); lines += ["", f"int8 input tensors identical: {ex.sum()} of {len(ex)} rows ({100 * ex.mean():.3f}%); timeout flags identical: {int((to == Tp).sum())} of {len(to)}.", ""]
    diff = np.flatnonzero(~ex); lines.append(f"Rows whose int8 input differs: {len(diff)} (listed with the features that differ; steps = C minus Python)")
    for r in diff[:200]:
        js = np.flatnonzero(q[r] != Qp[r]); lines.append(f"- series {sid[r]} row {rid[r]}: " + ", ".join(f"{cols[j]} ({int(q[r, j]) - int(Qp[r, j]):+d}; python scaled {Sp[r, j]:.5f}, C {sc[r, j]:.5f})" for j in js))
    if len(diff) > 200: lines.append(f"- ... {len(diff) - 200} more")
    (R / "results/device/c_features_check.md").write_text("\n".join(lines) + "\n")
    assert bad_nan == 0, "NaN pattern differs between C and Python"
    assert (to == Tp).all()
    assert len(diff) <= 0.01 * len(ex), "more than 1% of int8 inputs differ"
