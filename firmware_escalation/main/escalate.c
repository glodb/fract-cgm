#include <math.h>
#include "escalate.h"
#include "esc_params.h"
void esc_init(esc_state *s, int step_min) {
  s->step = step_min; s->nw = 360 / step_min; s->head = 0; s->ticks = 0;
  for (int i = 0; i < ESC_NMAX; i++) s->buf[i] = 0xFFFF;
}
int esc_tick(esc_state *s, int32_t t_min, float g, int8_t q, uint8_t rule_flags, uint8_t *out) {
  int ok = !isnan(g); uint16_t v = 0xFFFF;
  if (ok) { long r = lroundf(g); v = (uint16_t)(r < 0 ? 0 : (r > 65534 ? 65534 : r)); }
  s->buf[s->head] = v; s->head = (s->head + 1) % s->nw;                 // ring of the last nw slots, the current one is the newest
  uint16_t id = (uint16_t)(s->ticks & 0xFFFF); s->ticks++;
  if (!ok || q < ESC_QTHR) return 0;                                    // not scored, or below the level: send nothing
  uint32_t t = (uint32_t)t_min;
  out[0] = id & 0xFF; out[1] = id >> 8; out[2] = t & 0xFF; out[3] = (t >> 8) & 0xFF; out[4] = (t >> 16) & 0xFF; out[5] = (t >> 24) & 0xFF; out[6] = (uint8_t)q; out[7] = rule_flags;
  for (int i = 0; i < s->nw; i++) { uint16_t w = s->buf[(s->head + i) % s->nw]; out[ESC_HDR + 2 * i] = w & 0xFF; out[ESC_HDR + 2 * i + 1] = w >> 8; }   // oldest first
  return ESC_HDR + 2 * s->nw;
}
uint32_t esc_crc32(const uint8_t *p, int n) {
  uint32_t c = 0xFFFFFFFFu;
  for (int i = 0; i < n; i++) { c ^= p[i]; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u))); }
  return ~c;
}
