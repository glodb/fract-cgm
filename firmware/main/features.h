// Stage 1 feature pipeline in portable C (float32). Mirrors src/stage1_features.py + src/forecaster.py (clock-free, 27 inputs).
// One call to s1_tick() per SCHEDULED sample time, also when the reading is missing (g = NAN).
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define S1_NIN 27
#define S1_HMAX 24            // longest window: 120 min at 5-min sampling
typedef struct {
  int step;                   // 5 or 15 (minutes)
  int n;                      // rows seen so far
  int head;                   // ring write index
  float gf[S1_HMAX], d[S1_HMAX], res[S1_HMAX], ok[S1_HMAX], graw[S1_HMAX];
  int32_t t[S1_HMAX]; uint8_t valid[S1_HMAX];
  float last_valid_g; int32_t last_valid_t; int have_valid;
  float prev_raw; int prev_valid;
  float rate_prev; int have_rate_prev;
  int frozen_run;
  float gf_prev; int have_gf;
  int32_t el_prev_ge_T;       // timeout: previous row's elapsed >= T (0/1)
} s1_state;
typedef struct { float raw[S1_NIN]; float scaled[S1_NIN]; int8_t q[S1_NIN]; uint8_t timeout_alarm; } s1_out;
void s1_init(s1_state *s, int step_min);
void s1_tick(s1_state *s, int32_t t_min, float g, s1_out *o, float in_scale, int in_zero_point);
float s1_forecast(int step, const float *x);   // x = N inputs as the PC builds them; returns delta in SCALE units (net output)
#ifdef __cplusplus
}
#endif
