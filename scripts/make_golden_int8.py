"""Device plan Step 3 (TF venv: .venv_tf/bin/python): run the int8 TFLite model on the golden scaled inputs -> PC int8 reference.
Writes results/device/golden_pc.csv and data/interim/golden/golden_int8.npz."""
import json, numpy as np, tensorflow as tf, pandas as pd
meta = json.load(open("results/device/e20_export.json")); G = np.load("data/interim/golden/golden_py.npz")
it = tf.lite.Interpreter(model_path="results/device/stage1_cutoff_int8.tflite"); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]
si, zi = i["quantization"]; so, zo = o["quantization"]; assert abs(si - meta["input_scale"]) < 1e-9 and zi == meta["input_zero_point"]
q_thr = int(np.ceil(meta["thr_logit"] / so + zo - 1e-9)); out_rows = []; D = {}
for k in range(int(G["n_series"])):
    Xs = G[f"s{k}_Xs"]; g = G[f"s{k}_g"]; q = np.clip(np.round(Xs / si + zi), -128, 127).astype(np.int8); qo = np.empty(len(q), np.int8)
    for r in range(len(q)):
        it.set_tensor(i["index"], q[r:r + 1]); it.invoke(); qo[r] = it.get_tensor(o["index"])[0, 0]
    D[f"s{k}_qin"] = q; D[f"s{k}_qout"] = qo
    out_rows.append(pd.DataFrame(dict(golden_id=k, row=np.arange(len(q)), t_min=G[f"s{k}_t"], g=g, valid=~np.isnan(g), y_event=G[f"s{k}_y"], timeout_alarm=G[f"s{k}_to"],
        p_float=G[f"s{k}_p"], q_out=qo, logit_int8=(qo.astype(np.float32) - zo) * so, alarm_float=G[f"s{k}_p"] >= meta["thr_float"], alarm_int8=qo >= q_thr)))
np.savez_compressed("data/interim/golden/golden_int8.npz", **D, q_thr=q_thr, si=si, zi=zi, so=so, zo=zo)
df = pd.concat(out_rows); df.to_csv("results/device/golden_pc.csv", index=False)
v = df[df.valid]; print("rows", len(df), "scored", len(v), "q_thr", q_thr, "alarms float/int8", int(v.alarm_float.sum()), int(v.alarm_int8.sum()), "flips", int((v.alarm_float != v.alarm_int8).sum()))
