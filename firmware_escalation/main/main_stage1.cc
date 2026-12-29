// Deployment-like stage 1 for the memory measurement: int8 model + TFLM interpreter + C features, one window per second on a synthetic reading.
// No replay, no benchmark, no golden data, no serial protocol.
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "model_data.h"
#include "features.h"
#include "escalate.h"
#include "esc_params.h"
#ifndef S1_ESC
#define S1_ESC 1
#endif
#ifndef S1_ARENA
#define S1_ARENA 16384   // as shipped for Steps 2-6; override with cmake -D S1_ARENA=N
#endif
static constexpr int kArena = S1_ARENA;
alignas(16) static uint8_t arena[kArena];
extern "C" void app_main(void) {
  const tflite::Model* m = tflite::GetModel(stage1_cutoff_int8_tflite);
  tflite::MicroMutableOpResolver<1> r; r.AddFullyConnected();
  static tflite::MicroInterpreter interp(m, r, arena, kArena); interp.AllocateTensors();
  TfLiteTensor* in = interp.input(0); TfLiteTensor* out = interp.output(0); static s1_state S; static s1_out O; s1_init(&S, 5); int32_t t = 0;
#if S1_ESC
  static esc_state E; static uint8_t pay[ESC_MAXLEN]; static volatile uint32_t sink; esc_init(&E, 5);   // sink: keeps the payload from being optimised away; a real build hands it to the radio
#endif
  for (;;) {
    s1_tick(&S, t, 100.0f + (float)((t / 5) % 7), &O, in->params.scale, (int)in->params.zero_point); t += 5;
    for (int i = 0; i < S1_NIN; i++) in->data.int8[i] = O.q[i];
    interp.Invoke();
#if S1_ESC
    { uint8_t fl = (uint8_t)((O.raw[0] > 0.5f) | ((O.raw[1] > 0.5f) << 1) | ((O.raw[2] > 0.5f) << 2) | ((O.raw[3] > 0.5f) << 3)); int pl = esc_tick(&E, t - 5, 100.0f + (float)(((t - 5) / 5) % 7), out->data.int8[0], fl, pay); if (pl) sink += pay[pl - 1] + pl; }
#endif
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}
