// Escalation step (paper 1 device test). Keeps the last 360 minutes of readings as uint16 (0xFFFF = missing) and, when the int8 score is at or above ESC_QTHR,
// assembles the escalation payload (8-byte header + the window) into a caller buffer. Sending is done by the caller. Portable C, no heap.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define ESC_NMAX 72                         // 360 min / 5 min
#define ESC_HDR 8                           // window id u16, timestamp u32, int8 score, rule-flag byte
#define ESC_MAXLEN (ESC_HDR + 2 * ESC_NMAX)
typedef struct { uint16_t buf[ESC_NMAX]; int step; int nw; int head; uint32_t ticks; } esc_state;
void esc_init(esc_state *s, int step_min);
// One call per SCHEDULED sample time (also when the reading is missing, g = NAN). q = int8 model output of this window. Returns payload length, 0 = send nothing.
int esc_tick(esc_state *s, int32_t t_min, float g, int8_t q, uint8_t rule_flags, uint8_t *out);
uint32_t esc_crc32(const uint8_t *p, int n);   // standard CRC-32 (zlib), used only by the USB test link
#ifdef __cplusplus
}
#endif
