# Third-party software

No source code was copied from other projects into this repository (a search of all sources for copyright, licence, SPDX and "adapted from" notes found only citations of methods). What is used is installed or downloaded by you.

"Checked" means: read from the installed package's own metadata or licence file (Python packages: the versions in `requirements.txt`; ESP-IDF, esp-tflite-micro, esp-nn, zig and platform-tools: the `LICENSE`/`NOTICE` file of the copy used for the builds). Where that was not possible the entry says "see the project's page".

| Component | Used for | Licence | Source of the information |
|---|---|---|---|
| ESP-IDF v5.4 | firmware build | Apache-2.0 | checked: `LICENSE` of the v5.4 checkout (the framework also bundles components with other licences, see its own files) |
| esp-tflite-micro 1.4.4 (Espressif) | int8 inference on the board | Apache-2.0 | checked: `LICENSE` of the downloaded component |
| esp-nn 1.6.0 (Espressif, pulled in by esp-tflite-micro) | optimised kernels | Apache-2.0 | checked: `LICENSE` of the downloaded component |
| TensorFlow 2.22.0 (export environment only) | int8 export | Apache 2.0 | checked: package metadata |
| Keras 3.16.0 (export environment only) | int8 export | Apache License 2.0 | checked: package metadata |
| PyTorch 2.16.0 (CPU build) | training and evaluation | metadata says: Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND others (own code and bundled parts); see the `LICENSE` file inside the package | checked: package metadata |
| XGBoost 3.4.1 | stage 2 filter | Apache-2.0 | checked: package metadata |
| scikit-learn 1.10.0 | Isolation Forest baseline, helpers | BSD-3-Clause | checked: package metadata |
| NumPy 2.5.5 | arrays | BSD-3-Clause (the wheel also bundles code under 0BSD, MIT, Zlib, CC0-1.0) | checked: package metadata |
| pandas 3.1.2 | tables | BSD-3-Clause | checked: package metadata |
| SciPy 1.18.1 | statistics | BSD licence (classifier "BSD License"; the wheel bundles parts under other licences, see `LICENSE.txt` in the package) | checked: package metadata |
| matplotlib 3.11.2 | figures | Matplotlib licence (classifier "Python Software Foundation License"; see `LICENSE` in the package) | checked: package metadata |
| pyarrow 26.0.1 | parquet files | Apache-2.0 | checked: package metadata |
| zig 0.13.0 | cross-compiling the phone test program | MIT (Expat) | checked: `LICENSE` of the download |
| Android platform-tools (adb) | running the phone test program | mixed: its `NOTICE.txt` collects several licences, among them Apache-2.0, BSD-style and GPL parts; see the NOTICE file in the download | checked: `NOTICE.txt` (not summarised further) |
| openpyxl, xlrd, pyserial, pytest, tabulate and the other packages in `requirements.txt` | helpers | see the project's page | not checked |

The firmware project layout follows the usual ESP-IDF project structure (`CMakeLists.txt`, `main/`, `sdkconfig.defaults`). `firmware/dependencies.lock` records the exact component versions. The full list of Python packages with exact versions is in `requirements.txt` and `requirements-export.txt`.
