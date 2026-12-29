#include "features.h"
#include <math.h>
#include <string.h>
#include "stage1_params.h"

#ifdef S1_TIMING
#include "esp_cpu.h"
uint32_t s1_fc_cycles;   // cycles spent in the forecaster during the last s1_tick (benchmark build only; the host/test build has no hook)
#endif
#define NANF NAN
static const float FROZEN_MIN = 30.0f, RANGE_LOW = 40.0f, RANGE_HIGH = 400.0f, FC_SCALE = 50.0f;

static float fc_net(const float *x, int nin, const float *w0, const float *b0, const float *w1, const float *b1, const float *w2, const float *b2) {
  float h1[16], h2[8];
  for (int o = 0; o < 16; o++) { float a = b0[o]; for (int i = 0; i < nin; i++) a += w0[o * nin + i] * x[i]; h1[o] = a > 0 ? a : 0; }
  for (int o = 0; o < 8; o++) { float a = b1[o]; for (int i = 0; i < 16; i++) a += w1[o * 16 + i] * h1[i]; h2[o] = a > 0 ? a : 0; }
  float a = b2[0]; for (int i = 0; i < 8; i++) a += w2[i] * h2[i];
  return a;
}
float s1_forecast(int step, const float *x) {
  if (step == 5) return fc_net(x, 12, FC5_net_0_weight, FC5_net_0_bias, FC5_net_2_weight, FC5_net_2_bias, FC5_net_4_weight, FC5_net_4_bias);
  return fc_net(x, 4, FC15_net_0_weight, FC15_net_0_bias, FC15_net_2_weight, FC15_net_2_bias, FC15_net_4_weight, FC15_net_4_bias);
}
void s1_init(s1_state *s, int step_min) { memset(s, 0, sizeof *s); s->step = step_min; }

static inline int idx_back(const s1_state *s, int k) { return (s->head - 1 - k + 2 * S1_HMAX) % S1_HMAX; }   // k=0 current row (after write)
static int rows_in(const s1_state *s, int w) { return s->n < w ? s->n : w; }

void s1_tick(s1_state *s, int32_t t_min, float g, s1_out *o, float in_scale, int in_zp) {
  const int step = s->step; const int valid = !isnan(g);
  const float lim = step == 5 ? S1_RATE_LIMIT_5 : S1_RATE_LIMIT_15;
  float *x = o->raw; for (int i = 0; i < S1_NIN; i++) x[i] = NANF;
  // ---- rules
  float rate = NANF;
  if (valid && s->have_valid) rate = (g - s->last_valid_g) / (float)(t_min - s->last_valid_t);
  float rate_prev = s->have_rate_prev ? s->rate_prev : NANF;
  float since = s->have_valid ? (float)(t_min - s->last_valid_t) : 0.0f;
  int same = valid && s->n > 0 && s->prev_valid && (g - s->prev_raw == 0.0f);
  s->frozen_run = same ? s->frozen_run + 1 : 0; float run = (float)(s->frozen_run * step);
  int ratio_ok = (rate_prev > 0) || (rate / rate_prev > 1.5f);
  x[0] = (valid && (g <= RANGE_LOW || g >= RANGE_HIGH)) ? 1.f : 0.f;
  x[1] = fabsf(rate) > lim ? 1.f : 0.f;
  x[2] = run >= FROZEN_MIN - step ? 1.f : 0.f;
  x[3] = (rate < -2.0f && ratio_ok) ? 1.f : 0.f;
  x[4] = fabsf(rate) / fmaxf(lim, 1e-6f);
  x[5] = run; x[6] = since;
  if (!isnan(rate)) { s->rate_prev = rate; s->have_rate_prev = 1; }
  // ---- timeout (E26): one alarm per gap at the first scheduled time with elapsed >= T
  float T = step == 5 ? S1_TIMEOUT_MIN_5 : S1_TIMEOUT_MIN_15; int ge = 0;
  if (!valid && s->have_valid) { float el = (float)(t_min - s->last_valid_t); ge = el >= T - 1e-9f; }
  o->timeout_alarm = (uint8_t)(ge && !s->el_prev_ge_T); s->el_prev_ge_T = ge;
  // ---- push row
  float gf = valid ? g : (s->have_gf ? s->gf_prev : NANF);
  float dd = (s->n > 0) ? fabsf(gf - s->gf_prev) : NANF;                 // NaN-propagating, like pandas diff().abs()
  if (s->n > 0 && !s->have_gf) dd = NANF;
  int h = s->head; s->gf[h] = gf; s->d[h] = dd; s->t[h] = t_min; s->valid[h] = (uint8_t)valid; s->graw[h] = g; s->res[h] = 0; s->ok[h] = 0;
  s->head = (s->head + 1) % S1_HMAX; s->n++;
  // ---- forecaster (needs N+1 finite raw readings on an exact regular grid)
  const int N = 60 / step;
  if (s->n >= N + 1) {
    int good = 1; for (int k = 0; k <= N; k++) { int j = idx_back(s, k); if (isnan(s->graw[j])) { good = 0; break; } }
    if (good && (s->t[idx_back(s, 0)] - s->t[idx_back(s, N)]) == N * step) {
      float xin[12]; float last = s->graw[idx_back(s, 1)];
      for (int m = 0; m < N - 1; m++) xin[m] = (s->graw[idx_back(s, N - m)] - last) / FC_SCALE;
      xin[N - 1] = last / 100.0f;
      
#ifdef S1_TIMING
      uint32_t c0 = esp_cpu_get_cycle_count();
#endif
      float dpred = s1_forecast(step, xin);
#ifdef S1_TIMING
      s1_fc_cycles = esp_cpu_get_cycle_count() - c0;
#endif
       float fc = xin[N - 1] * 100.0f + dpred * FC_SCALE;
      float r = (g - fc) / 10.0f; r = r < -10 ? -10 : (r > 10 ? 10 : r); s->res[h] = r; s->ok[h] = 1;
    }
  }
  // ---- window statistics on gf
  x[7] = gf;
  for (int wi = 0; wi < 2; wi++) {
    int W = wi ? 120 : 30; int w = (int)lroundf((float)W / step); if (w < 2) w = 2; int m = rows_in(s, w);
    int cnt = 0; float sum = 0, mn = INFINITY, mx = -INFINITY;
    for (int k = 0; k < m; k++) { float v = s->gf[idx_back(s, k)]; if (!isnan(v)) { cnt++; sum += v; if (v < mn) mn = v; if (v > mx) mx = v; } }
    float mean = NANF, sdv = NANF, smin = NANF, smax = NANF, slope = NANF;
    if (cnt >= 2) { mean = sum / cnt; float ss = 0; for (int k = 0; k < m; k++) { float v = s->gf[idx_back(s, k)]; if (!isnan(v)) ss += (v - mean) * (v - mean); } sdv = sqrtf(ss / (cnt - 1)); smin = mn; smax = mx; }
    if (s->n >= w) slope = (gf - s->gf[idx_back(s, w - 1)]) / ((float)(w - 1) * step);
    int b = wi ? 17 : 12;  // mean,std,min,max,slope positions: 30 -> 13..17 ; 120 -> 18..22
    b = wi ? 18 : 13; x[b] = mean; x[b + 1] = sdv; x[b + 2] = smin; x[b + 3] = smax; x[b + 4] = slope;
    if (wi) x[8] = gf - mean;                                         // dev120
  }
  int w60 = (int)lroundf(60.0f / step); if (w60 < 2) w60 = 2; int m60 = rows_in(s, w60);
  { float mj = NANF; int any = 0; float miss = 0, vs = 0;
    for (int k = 0; k < m60; k++) { int j = idx_back(s, k); if (!isnan(s->d[j])) { if (!any || s->d[j] > mj) mj = s->d[j]; any = 1; } miss += s->valid[j] ? 0.f : 1.f; vs += s->valid[j] ? 1.f : 0.f; }
    x[9] = mj; x[10] = miss / m60; x[11] = vs / w60; }
  x[12] = step / 15.0f;
  // ---- forecast-residual features
  { int w = 60 / step; if (w < 2) w = 2; int m = rows_in(s, w); float amax = 0, sr = 0, so = 0;
    for (int k = 0; k < m; k++) { int j = idx_back(s, k); float a = fabsf(s->res[j]); if (a > amax) amax = a; sr += s->res[j]; so += s->ok[j]; }
    x[23] = s->res[h]; x[24] = amax; x[25] = sr / (so < 1 ? 1 : so); x[26] = s->ok[h]; }
  // ---- update memory
  if (valid) { s->last_valid_g = g; s->last_valid_t = t_min; s->have_valid = 1; s->gf_prev = g; s->have_gf = 1; }
  s->prev_raw = g; s->prev_valid = valid;
  // ---- scale + quantise
  for (int i = 0; i < S1_NIN; i++) {
    float v = (x[i] - S1_MU[i]) / S1_SD[i]; if (isnan(v)) v = 0; v = v < -6 ? -6 : (v > 6 ? 6 : v); o->scaled[i] = v;
    float q = nearbyintf(v / in_scale + (float)in_zp);   /* same order as numpy: round(x/scale + zp), ties to even */ q = q < -128 ? -128 : (q > 127 ? 127 : q); o->q[i] = (int8_t)q;
  }
}
