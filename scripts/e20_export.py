"""E20 step 2 (TF venv: .venv_tf/bin/python): full-integer int8 TFLite export of the deployed 29-32-16-1 classifier (logit output, int8 in/out),
representative data = 20000 scaled TRAINING rows. Runs the int8 model over val/test rows -> data/interim/e20/int8_*.npz; writes
results/device/stage1_cutoff_int8.tflite, results/device/e20_export.json (scales, zero points, SHA-256, op list)."""
import json, hashlib, io, contextlib
import numpy as np, tensorflow as tf
W = np.load("data/interim/e20/weights.npz"); calib = np.load("data/interim/e20/calib.npz")["X"]
m = tf.keras.Sequential([tf.keras.Input((W["hidden.0.weight"].shape[1],), batch_size=1), tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)])
for layer, (w, b) in zip(m.layers, (("hidden.0", "hidden.0"), ("hidden.1", "hidden.1"), ("out", "out"))):
    layer.set_weights([W[w + ".weight"].T, W[b + ".bias"]])
x = calib[:2000]; ref = m(x).numpy().ravel()
conv = tf.lite.TFLiteConverter.from_keras_model(m); conv.optimizations = [tf.lite.Optimize.DEFAULT]
def rep():
    for c in calib: yield [c[None].astype(np.float32)]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
blob = conv.convert(); open("results/device/stage1_cutoff_int8.tflite", "wb").write(blob)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): tf.lite.experimental.Analyzer.analyze(model_content=blob)
it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]
si, zi = i["quantization"]; so, zo = o["quantization"]
ops = sorted({l.split("Op#")[1].split("(")[0].split()[-1] if False else l.strip() for l in buf.getvalue().splitlines() if "Op#" in l})
meta = dict(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob), input_dtype=str(i["dtype"]), output_dtype=str(o["dtype"]), input_scale=float(si), input_zero_point=int(zi),
            output_scale=float(so), output_zero_point=int(zo), ops=ops, tf=tf.__version__, thr_float=float(W["thr"]),
            thr_logit=float(np.log(W["thr"] / (1 - W["thr"]))), keras_vs_torch_note="weights copied from results/stage1_models.pt (cutoff)")
json.dump(meta, open("results/device/e20_export.json", "w"), indent=1); print(json.dumps({k: v for k, v in meta.items() if k != "ops"}, indent=1)); print("\n".join(ops))
def run(X):
    q = np.clip(np.round(X / si + zi), -128, 127).astype(np.int8); out = np.empty(len(X), np.int8)
    for k in range(len(X)):
        it.set_tensor(i["index"], q[k:k + 1]); it.invoke(); out[k] = it.get_tensor(o["index"])[0, 0]
    return q, out
import glob
for f in ["val"] + [f"test_seed{s}" for s in range(1, 11)]:
    d = np.load(f"data/interim/e20/{f}.npz"); q, out = run(d["X"])
    np.savez_compressed(f"data/interim/e20/int8_{f}.npz", q_in=q, q_out=out, logit_int8=(out.astype(np.float32) - zo) * so); print(f, len(out), flush=True)
