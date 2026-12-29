"""E30 int8 export (TF venv: .venv_tf/bin/python): full-integer TFLite for each autoencoder net (small/large x 5/15 min), float input/output quantised to int8, representative data = 20,000 clean training windows.
Records size, op list, parameters, SHA-256 and float-vs-int8 decision flips on a random 50,000-window subset of DEV1 (decision = mean squared error between the float input and the dequantised int8 output >= the locked DEV1 threshold at 0.1/0.2/0.3/0.5 FA/day). Output results/e30/ae_int8_report.csv, results/e30/*.tflite."""
import json, hashlib, io, contextlib
import numpy as np, pandas as pd, tensorflow as tf
TH = json.load(open("results/e30/ae_thresholds.json")); rows = []
for k in ("small", "large"):
    for st in (5, 15):
        W = np.load(f"data/interim/e30/w_{k}_{st}.npz"); rep = np.load(f"data/interim/e30/rep_{st}.npy"); X = np.load(f"data/interim/e30/dev1_{st}.npy"); d = X.shape[1]
        ws = [(W[f"{i}.weight"].T, W[f"{i}.bias"]) for i in (0, 2, 4, 6)]
        m = tf.keras.Sequential([tf.keras.Input((d,), batch_size=1), tf.keras.layers.Dense(ws[0][0].shape[1], activation="relu"), tf.keras.layers.Dense(ws[1][0].shape[1], activation="relu"), tf.keras.layers.Dense(ws[2][0].shape[1], activation="relu"), tf.keras.layers.Dense(d)])
        for layer, (w, b) in zip(m.layers, ws): layer.set_weights([w, b])
        conv = tf.lite.TFLiteConverter.from_keras_model(m); conv.optimizations = [tf.lite.Optimize.DEFAULT]
        def rep_gen():
            for c in rep: yield [c[None].astype(np.float32)]
        conv.representative_dataset = rep_gen; conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
        blob = conv.convert(); path = f"results/e30/ae_{k}_{st}min_int8.tflite"; open(path, "wb").write(blob)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): tf.lite.experimental.Analyzer.analyze(model_content=blob)
        ops = sorted({l.split("(")[0].split()[-1].split("#")[-1] if False else l.strip().split("(")[0] for l in buf.getvalue().splitlines() if "Op#" in l})
        it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; si, zi = i["quantization"]; so, zo = o["quantization"]
        q = np.clip(np.round(X / si + zi), -128, 127).astype(np.int8); out = np.empty_like(q)
        for r in range(len(q)): it.set_tensor(i["index"], q[r:r + 1]); it.invoke(); out[r] = it.get_tensor(o["index"])[0]
        mse_q = ((X - (out.astype(np.float32) - zo) * so) ** 2).mean(1)
        net = [W[f"{n}.weight"] for n in (0, 2, 4, 6)]; Xf = X.copy(); h = Xf
        for (w, b), relu in zip(ws, (1, 1, 1, 0)): h = h @ w + b; h = np.maximum(h, 0) if relu else h
        mse_f = ((X - h) ** 2).mean(1)
        r = dict(model=f"ae_{k}", rate=st, params=int(sum(w.size + b.size for w, b in ws)), tflite_bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()[:16], ops=";".join(sorted(set(ops))), in_scale=float(si), in_zp=int(zi), out_scale=float(so), out_zp=int(zo), n_windows=len(X), mean_abs_mse_diff=float(np.abs(mse_f - mse_q).mean()))
        for tg in ("0.1", "0.2", "0.3", "0.5"):
            t = TH[f"ae_{k}"][tg]; r[f"flips_at_{tg}"] = int(((mse_f >= t) != (mse_q >= t)).sum()); r[f"alarms_float_at_{tg}"] = int((mse_f >= t).sum())
        rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv("results/e30/ae_int8_report.csv", index=False)
