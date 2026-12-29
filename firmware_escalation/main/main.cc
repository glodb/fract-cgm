// Step 2: boot banner + one inference on a fixed input. No Wi-Fi/BLE, no PSRAM.
#include <stdio.h>
#include <string.h>
#include "esp_chip_info.h"
#include "esp_clk_tree.h"
#include "esp_idf_version.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_private/esp_clk.h"
#include "mbedtls/sha256.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "model_data.h"
#include "features.h"
#include "driver/uart.h"
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_cpu.h"
#include "escalate.h"
#include "esc_params.h"
#ifndef S1_ESC
#define S1_ESC 1   // escalation step on (default); -D S1_ESC=0 compiles it out (control build = the old firmware)
#endif
extern "C" uint32_t s1_fc_cycles;
extern const uint8_t gold_start[] asm("_binary_golden_raw_bin_start");
#define S1_QTHR (-19)   // smallest int8 output whose dequantised logit >= logit(0.30357) (results/device/e20_export.json)

#ifndef S1_ARENA
#define S1_ARENA 16384   // as shipped for Steps 2-6; override with cmake -D S1_ARENA=N
#endif
static constexpr int kArena = S1_ARENA;
alignas(16) static uint8_t arena[kArena];


// ---- Step 5 benchmark: golden readings from flash (embedded binary), no serial I/O inside the timed region.
struct BenchArgs { tflite::MicroInterpreter* ip; int pass; SemaphoreHandle_t done; };
static uint32_t b_tick[2600], b_fc[2600], b_inv[2600], b_us[2600], b_esc[2600]; static uint8_t b_sent[2600]; static uint8_t esc_pay[ESC_MAXLEN];
static void bench_task(void* arg) {
  BenchArgs* A = (BenchArgs*)arg; TfLiteTensor* in = A->ip->input(0); char ln[96]; auto emit = [&](int len) { uart_write_bytes(UART_NUM_0, ln, len); };
  const uint8_t* p = gold_start; uint32_t ns; memcpy(&ns, p, 4); p += 4;
  const uint8_t* sp[8]; uint32_t sstep[8], sn[8];
  for (uint32_t k = 0; k < ns; k++) { memcpy(&sstep[k], p, 4); memcpy(&sn[k], p + 4, 4); sp[k] = p + 8; p += 8 + 8 * sn[k]; }
  { s1_state W; s1_out O; s1_init(&W, (int)sstep[0]); for (int r = 0; r < 20; r++) { int32_t t; float g; memcpy(&t, sp[0] + 8 * r, 4); memcpy(&g, sp[0] + 8 * r + 4, 4); s1_tick(&W, t, g, &O, in->params.scale, (int)in->params.zero_point); for (int i = 0; i < S1_NIN; i++) in->data.int8[i] = O.q[i]; A->ip->Invoke(); } }   // 20 warm-up windows, not recorded
  emit(snprintf(ln, sizeof ln, "BI pass=%d cpu_hz=%d series=%u\n", A->pass, esp_clk_cpu_freq(), (unsigned)ns));
  for (uint32_t k = 0; k < ns; k++) {
    s1_state S; s1_out O; s1_init(&S, (int)sstep[k]); esc_state EB; esc_init(&EB, (int)sstep[k]);
    for (uint32_t r = 0; r < sn[k]; r++) {
      int32_t t; float g; memcpy(&t, sp[k] + 8 * r, 4); memcpy(&g, sp[k] + 8 * r + 4, 4);   // fetch from flash before the timer starts
      s1_fc_cycles = 0; int64_t u0 = esp_timer_get_time(); uint32_t c0 = esp_cpu_get_cycle_count();
      s1_tick(&S, t, g, &O, in->params.scale, (int)in->params.zero_point);
      uint32_t c1 = esp_cpu_get_cycle_count();
      for (int i = 0; i < S1_NIN; i++) in->data.int8[i] = O.q[i];
      A->ip->Invoke();
      uint32_t c2 = esp_cpu_get_cycle_count(); int pl = 0;
#if S1_ESC
      { int8_t qo = A->ip->output(0)->data.int8[0]; uint8_t fl = (uint8_t)((O.raw[0] > 0.5f) | ((O.raw[1] > 0.5f) << 1) | ((O.raw[2] > 0.5f) << 2) | ((O.raw[3] > 0.5f) << 3)); pl = esc_tick(&EB, t, g, qo, fl, esc_pay); }
#endif
      uint32_t c3 = esp_cpu_get_cycle_count(); int64_t u1 = esp_timer_get_time();
      b_tick[r] = c1 - c0; b_fc[r] = s1_fc_cycles; b_inv[r] = c2 - c1; b_us[r] = (uint32_t)(u1 - u0); b_esc[r] = c3 - c2; b_sent[r] = pl ? 1 : 0;
    }
    for (uint32_t r = 0; r < sn[k]; r++) emit(snprintf(ln, sizeof ln, "b %d %u %u %u %u %u %u %u %u %u\n", A->pass, (unsigned)k, (unsigned)sstep[k], (unsigned)r, (unsigned)b_tick[r], (unsigned)b_fc[r], (unsigned)b_inv[r], (unsigned)b_us[r], (unsigned)b_esc[r], (unsigned)b_sent[r]));
  }
  emit(snprintf(ln, sizeof ln, "BH bench_task_stack_high_water_free_bytes=%u\n", (unsigned)uxTaskGetStackHighWaterMark(NULL) * (unsigned)sizeof(StackType_t)));
  emit(snprintf(ln, sizeof ln, "BD %d\n", A->pass)); uart_wait_tx_done(UART_NUM_0, 2000); xSemaphoreGive(A->done); vTaskDelete(NULL);
}

extern "C" void app_main(void) {
  esp_chip_info_t ci; esp_chip_info(&ci);
  uint8_t h[32]; mbedtls_sha256(stage1_cutoff_int8_tflite, stage1_cutoff_int8_tflite_len, h, 0);
  printf("\n=== FRACT stage1 step2 ===\nchip model=%d revision=%d cores=%d\ncpu_hz=%d\nidf=%s\nmodel_bytes=%u\nmodel_sha256=", (int)ci.model, (int)ci.revision, (int)ci.cores, esp_clk_cpu_freq(), esp_get_idf_version(), stage1_cutoff_int8_tflite_len);
  for (int i = 0; i < 32; i++) printf("%02x", h[i]);
  printf("\narena_reserved=%d (internal RAM)\nfree_internal_heap=%u\n", kArena, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  const tflite::Model* m = tflite::GetModel(stage1_cutoff_int8_tflite);
  tflite::MicroMutableOpResolver<1> r; r.AddFullyConnected();
  tflite::MicroInterpreter interp(m, r, arena, kArena);
  if (interp.AllocateTensors() != kTfLiteOk) { printf("ALLOCATE FAILED\n"); return; }
  TfLiteTensor* in = interp.input(0); TfLiteTensor* out = interp.output(0);
  printf("heap_after_interpreter_setup: free_internal=%u min_free_internal=%u largest_block=%u psram_free=%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_total_size(MALLOC_CAP_SPIRAM));
  printf("input n=%d scale=%.7f zp=%d | output scale=%.8f zp=%d | arena_used=%u\n", (int)in->bytes, in->params.scale, (int)in->params.zero_point, out->params.scale, (int)out->params.zero_point, (unsigned)interp.arena_used_bytes());
  for (int i = 0; i < (int)in->bytes; i++) in->data.int8[i] = (int8_t)in->params.zero_point;   // fixed input: all scaled features = 0
  TfLiteStatus st = interp.Invoke(); int8_t q0 = out->data.int8[0];
  printf("invoke_status=%d out_int8=%d\nREPLAY_READY (line protocol on UART0 (the COM bridge, /dev/ttyACM0), 115200 baud: P, S <step>, R <k> <r> <t_min> <g>, M <k> <r> q0..q26)\n", (int)st, q0);
  fflush(stdout); uart_wait_tx_done(UART_NUM_0, 1000); uart_driver_install(UART_NUM_0, 4096, 4096, 0, NULL, 0);
  static char line[400], rep[512], wrep[420]; static uint8_t pay[ESC_MAXLEN]; static uint32_t tot_sent = 0, tot_bytes = 0, tot_scored = 0; int n = 0; s1_state S; s1_init(&S, 5); s1_out O; static esc_state E; esc_init(&E, 5);
  auto reply = [&](int len) { uart_write_bytes(UART_NUM_0, rep, len); };
  auto run_model = [&](const int8_t* q) { for (int i = 0; i < S1_NIN; i++) in->data.int8[i] = q[i]; interp.Invoke(); return (int)out->data.int8[0]; };
  for (;;) {
    uint8_t c; if (uart_read_bytes(UART_NUM_0, &c, 1, portMAX_DELAY) != 1) continue;
    if (c == '\r') continue;
    if (c != '\n') { if (n < (int)sizeof(line) - 1) line[n++] = (char)c; continue; }
    line[n] = 0; n = 0; char* p = line;
    if (line[0] == 'P') { reply(snprintf(rep, sizeof rep, "PONG\n")); }
    else if (line[0] == 'S') { s1_init(&S, atoi(p + 1)); esc_init(&E, S.step); reply(snprintf(rep, sizeof rep, "OK %d\n", S.step)); }
    else if (line[0] == 'R') {
      char* e; long k = strtol(p + 1, &e, 10); long r = strtol(e, &e, 10); long t = strtol(e, &e, 10); float g = strtof(e, &e);
      s1_tick(&S, (int32_t)t, g, &O, in->params.scale, (int)in->params.zero_point);
      int qo = run_model(O.q); int len = snprintf(rep, sizeof rep, "O %ld %ld", k, r);
      for (int i = 0; i < S1_NIN; i++) len += snprintf(rep + len, sizeof rep - len, " %d", O.q[i]);
      len += snprintf(rep + len, sizeof rep - len, " %d %d %d %d\n", qo, (int)O.timeout_alarm, (int)(O.raw[0] > 0.5f) | ((int)(O.raw[1] > 0.5f) << 1) | ((int)(O.raw[2] > 0.5f) << 2) | ((int)(O.raw[3] > 0.5f) << 3), qo >= S1_QTHR);
      reply(len);
#if S1_ESC
      { uint8_t fl = (uint8_t)((O.raw[0] > 0.5f) | ((O.raw[1] > 0.5f) << 1) | ((O.raw[2] > 0.5f) << 2) | ((O.raw[3] > 0.5f) << 3));
        if (!(g != g)) tot_scored++;
        int pl = esc_tick(&E, (int32_t)t, g, (int8_t)qo, fl, pay);
        if (pl) {   // USB test link: one text line per sent window, payload as hex + CRC-32 of the payload bytes (framing, hex and CRC are NOT payload bytes)
          int w = snprintf(wrep, sizeof wrep, "W %ld %ld %d ", k, r, pl);
          for (int i = 0; i < pl; i++) w += snprintf(wrep + w, sizeof wrep - w, "%02x", pay[i]);
          w += snprintf(wrep + w, sizeof wrep - w, " %08x\n", (unsigned)esc_crc32(pay, pl)); uart_write_bytes(UART_NUM_0, wrep, w); tot_sent++; tot_bytes += pl; } }
#endif
    } else if (line[0] == 'Q') {
      reply(snprintf(rep, sizeof rep, "Q scored=%u sent=%u bytes=%u qthr=%d\n", (unsigned)tot_scored, (unsigned)tot_sent, (unsigned)tot_bytes, (int)ESC_QTHR)); tot_sent = tot_bytes = tot_scored = 0;
    } else if (line[0] == 'H') {
      reply(snprintf(rep, sizeof rep, "H free_internal=%u min_free_internal=%u largest_block=%u arena_used=%u arena_reserved=%d main_task_stack_high_water_free_bytes=%u psram_total=%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL), (unsigned)interp.arena_used_bytes(), kArena, (unsigned)uxTaskGetStackHighWaterMark(NULL) * (unsigned)sizeof(StackType_t), (unsigned)heap_caps_get_total_size(MALLOC_CAP_SPIRAM)));
    } else if (line[0] == 'B') {
      BenchArgs A = {&interp, atoi(p + 1), xSemaphoreCreateBinary()};
      xTaskCreatePinnedToCore(bench_task, "bench", 16384, &A, configMAX_PRIORITIES - 2, NULL, 1); xSemaphoreTake(A.done, portMAX_DELAY); vSemaphoreDelete(A.done);
    } else if (line[0] == 'M') {
      char* e; long k = strtol(p + 1, &e, 10); long r = strtol(e, &e, 10); int8_t q[S1_NIN]; for (int i = 0; i < S1_NIN; i++) q[i] = (int8_t)strtol(e, &e, 10);
      reply(snprintf(rep, sizeof rep, "A %ld %ld %d\n", k, r, run_model(q)));
    } else reply(snprintf(rep, sizeof rep, "ERR\n"));
  }
}
