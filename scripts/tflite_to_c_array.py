"""Turns a .tflite file into the C array header used by the firmware (same layout as `xxd -i`, with alignas(16)).
Usage: python scripts/tflite_to_c_array.py results/device/stage1_cutoff_int8.tflite firmware/main/model_data.h
The array is named after the file: stage1_cutoff_int8.tflite -> stage1_cutoff_int8_tflite."""
import sys, os, re
src, dst = sys.argv[1], sys.argv[2]
b = open(src, "rb").read(); name = re.sub(r"\W", "_", os.path.basename(src))
lines = ["  " + ", ".join(f"0x{x:02x}" for x in b[i:i + 12]) for i in range(0, len(b), 12)]
open(dst, "w").write(f"alignas(16) const unsigned char {name}[] = {{\n" + ",\n".join(lines) + f"\n}};\nconst unsigned int {name}_len = {len(b)};\n")
