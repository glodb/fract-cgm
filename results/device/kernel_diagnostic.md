# Which kernel does the board agree with? (check A, identical int8 inputs, 9696 rows)

Number of rows whose int8 output differs (max |diff| in steps; decision flips at the locked threshold):

|  | PC TFLite, XNNPACK delegate (the default, used for golden_pc.csv) | PC TFLite, reference kernels | board, ESP-NN kernels ON (the measured build) | board, ESP-NN OFF (TFLM reference kernels) |
|---|---|---|---|---|
| PC TFLite, XNNPACK delegate (the default, used for golden_pc.csv) | - | 308 (1; 0) | 319 (1; 0) | 319 (1; 0) |
| PC TFLite, reference kernels | 308 (1; 0) | - | 83 (1; 0) | 83 (1; 0) |
| board, ESP-NN kernels ON (the measured build) | 319 (1; 0) | 83 (1; 0) | - | 0 (0; 0) |
| board, ESP-NN OFF (TFLM reference kernels) | 319 (1; 0) | 83 (1; 0) | 0 (0; 0) | - |
