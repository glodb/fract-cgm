// Deployment-like stage 1 for the memory measurement: int8 model + TFLM interpreter + C features, one window per second on a synthetic reading.
// No replay, no benchmark, no golden data, no serial protocol.
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "model_data.h"
#include "features.h"
#ifndef S1_ARENA
#define S1_ARENA 16384   // as shipped for Steps 2-6; override with cmake -D S1_ARENA=N
#endif
static constexpr int kArena = S1_ARENA;
alignas(16) static uint8_t arena[kArena];
extern "C" void app_main(void) {
  const tflite::Model* m = tflite::GetModel(stage1_cutoff_int8_tflite);
  tflite::MicroMutableOpResolver<1> r; r.AddFullyConnected();
  static tflite::MicroInterpreter interp(m, r, arena, kArena); interp.AllocateTensors();
  TfLiteTensor* in = interp.input(0); static s1_state S; static s1_out O; s1_init(&S, 5); int32_t t = 0;
  for (;;) {
    s1_tick(&S, t, 100.0f + (float)((t / 5) % 7), &O, in->params.scale, (int)in->params.zero_point); t += 5;
    for (int i = 0; i < S1_NIN; i++) in->data.int8[i] = O.q[i];
    interp.Invoke(); vTaskDelay(pdMS_TO_TICKS(1000));
  }
}
