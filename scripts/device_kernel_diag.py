"""Step 4 diagnostic (TF venv: .venv_tf/bin/python): which int8 kernel does the board's output agree with? Inputs are identical on the board and the PC (check A),
so any output difference is the kernel. Writes results/device/kernel_diagnostic.md."""
import numpy as np, tensorflow as tf, pandas as pd
I = np.load("data/interim/golden/golden_int8.npz"); G = np.load("data/interim/golden/golden_py.npz"); ns = int(G["n_series"])
q = np.concatenate([I[f"s{k}_qin"] for k in range(ns)]); pc = np.concatenate([I[f"s{k}_qout"] for k in range(ns)]).astype(int); q_thr = int(I["q_thr"])
def run(**kw):
    it = tf.lite.Interpreter(model_path="results/device/stage1_cutoff_int8.tflite", **kw); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; out = np.empty(len(q), int)
    for r in range(len(q)): it.set_tensor(i["index"], q[r:r + 1]); it.invoke(); out[r] = it.get_tensor(o["index"])[0, 0]
    return out
ref = run(experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
src = {"PC TFLite, XNNPACK delegate (the default, used for golden_pc.csv)": pc, "PC TFLite, reference kernels": ref}
for nm, f in (("board, ESP-NN kernels ON (the measured build)", "results/device/golden_board_A.csv"), ("board, ESP-NN OFF (TFLM reference kernels)", "results/device/golden_board_A_noespnn.csv")): src[nm] = pd.read_csv(f).q_out.values.astype(int)
names = list(src); L = ["# Which kernel does the board agree with? (check A, identical int8 inputs, {} rows)".format(len(q)), "", "Number of rows whose int8 output differs (max |diff| in steps; decision flips at the locked threshold):", "", "| " + " | ".join([""] + names) + " |", "|" + "---|" * (len(names) + 1)]
for a in names: L.append("| " + a + " | " + " | ".join("-" if a == b else f"{int((src[a] != src[b]).sum())} ({int(np.abs(src[a] - src[b]).max())}; {int(((src[a] >= q_thr) != (src[b] >= q_thr)).sum())})" for b in names) + " |")
open("results/device/kernel_diagnostic.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
