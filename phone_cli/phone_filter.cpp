// Paper 1, phone stage test: the locked stage-2 filter (XGBoost V2, 95 inputs) and the persistence rule as a small command-line program (no app, no Bluetooth).
// Input: model file (phone_export.py), stream file (1 byte step + 9-byte messages, MESSAGE.md). Output: one CSV line per message with the decision and timings.
// The 27 stage-1 inputs come from the board's own portable C code (firmware/main/features.c, float32); the two unbounded counters are taken from the message.
// Only the last 314 rows of readings, scores and rule flags are kept (26 h + 5 min at 5-min sampling). Nothing is tuned.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <time.h>
extern "C" {
#include "features.h"
}
static const int R = 314;                       // history rows kept: 24 h of past rows + 2 h of stage-1 lookback + the previous row
static const float NAN_F = NAN;
struct Model {
  float mu[27], sd[27], w0[32 * 27], b0[32], w1[16 * 32], b1[16], w2[16], b2, thr_s, thr[4], base;
  std::vector<int> off, nn; std::vector<int32_t> left, right, feat; std::vector<float> cond; std::vector<uint8_t> dl;
} M;
static bool rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }
static bool load_model(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) return false; char mg[4]; uint32_t ver; if (!rd(f, mg, 4) || memcmp(mg, "PHM1", 4) || !rd(f, &ver, 4)) return false;
  rd(f, M.mu, 108); rd(f, M.sd, 108); rd(f, M.w0, sizeof M.w0); rd(f, M.b0, sizeof M.b0); rd(f, M.w1, sizeof M.w1); rd(f, M.b1, sizeof M.b1); rd(f, M.w2, sizeof M.w2); rd(f, &M.b2, 4);
  rd(f, &M.thr_s, 4); rd(f, M.thr, 16); uint32_t nt; rd(f, &M.base, 4); rd(f, &nt, 4);
  for (uint32_t t = 0; t < nt; t++) {
    uint32_t n; rd(f, &n, 4); M.off.push_back((int)M.left.size()); M.nn.push_back((int)n); size_t o = M.left.size();
    M.left.resize(o + n); M.right.resize(o + n); M.feat.resize(o + n); M.cond.resize(o + n); M.dl.resize(o + n);
    rd(f, &M.left[o], 4 * n); rd(f, &M.right[o], 4 * n); rd(f, &M.feat[o], 4 * n); rd(f, &M.cond[o], 4 * n); rd(f, &M.dl[o], n);
  }
  fclose(f); return true;
}
static float stage1_p(const float *raw) {
  float x[27], h1[32], h2[16];
  for (int i = 0; i < 27; i++) { float v = std::isnan(raw[i]) ? 0.f : (raw[i] - M.mu[i]) / M.sd[i]; x[i] = v > 6.f ? 6.f : (v < -6.f ? -6.f : v); }
  for (int o = 0; o < 32; o++) { float a = M.b0[o]; for (int i = 0; i < 27; i++) a += M.w0[o * 27 + i] * x[i]; h1[o] = a > 0 ? a : 0; }
  for (int o = 0; o < 16; o++) { float a = M.b1[o]; for (int i = 0; i < 32; i++) a += M.w1[o * 32 + i] * h1[i]; h2[o] = a > 0 ? a : 0; }
  float a = M.b2; for (int i = 0; i < 16; i++) a += M.w2[i] * h2[i];
  return 1.f / (1.f + expf(-a));
}
static float xgb_score(const float *x) {
  float m = M.base;
  for (size_t t = 0; t < M.off.size(); t++) {
    const int o = M.off[t]; int i = 0;
    while (M.left[o + i] != -1) { float v = x[M.feat[o + i]]; i = std::isnan(v) ? (M.dl[o + i] ? M.left[o + i] : M.right[o + i]) : (v < M.cond[o + i] ? M.left[o + i] : M.right[o + i]); }
    m += M.cond[o + i];
  }
  return 1.f / (1.f + expf(-m));
}
// ---- history ring (R rows): glucose as read (NaN = missing), stage-1 float score (NaN where no reading), rule flag
struct Hist { double g[R], p[R]; uint8_t rule[R]; int n = 0, head = 0;
  void push(double gg, double pp, int rr) { g[head] = gg; p[head] = pp; rule[head] = (uint8_t)rr; head = (head + 1) % R; n++; }
  // k rows back, k = 0 is the current row; NaN before the start of the series
  double G(int k) const { return k >= n || k >= R ? NAN : g[(head - 1 - k + 2 * R) % R]; }
  double P(int k) const { return k >= n || k >= R ? NAN : p[(head - 1 - k + 2 * R) % R]; }
  int Rl(int k) const { return k >= n || k >= R ? 0 : rule[(head - 1 - k + 2 * R) % R]; } };
static double quant(std::vector<double> &v, double q) { std::sort(v.begin(), v.end()); double pos = q * (v.size() - 1); size_t lo = (size_t)floor(pos), hi = std::min(lo + 1, v.size() - 1); return v[lo] + (v[hi] - v[lo]) * (pos - lo); }
static void roll_past(const Hist &h, bool useP, int w, std::vector<double> &out) {   // values of rows t-w .. t-1 that are not NaN
  out.clear(); for (int k = 1; k <= w; k++) { double v = useP ? h.P(k) : h.G(k); if (!std::isnan(v)) out.push_back(v); } }
static void window_feats(const Hist &h, int step, double *o) {
  const int nW = 720 / step; double W[144]; for (int j = 0; j < nW; j++) W[j] = h.G(nW - 1 - j);
  const double last = W[nW - 1]; int q = 0;
  for (int hrs : {1, 3, 6, 12}) {
    int k = std::min(nW, std::max(2, (int)lround(hrs * 60.0 / step))); const double *X = W + (nW - k);
    double s = 0, mn = INFINITY, mx = -INFINITY; int c = 0; for (int i = 0; i < k; i++) if (!std::isnan(X[i])) { s += X[i]; c++; mn = std::min(mn, X[i]); mx = std::max(mx, X[i]); }
    double mean = c ? s / c : NAN, sd = NAN; if (c) { double a = 0; for (int i = 0; i < k; i++) if (!std::isnan(X[i])) a += (X[i] - mean) * (X[i] - mean); sd = sqrt(a / c); }
    if (!c) { mn = NAN; mx = NAN; }
    int kf = std::max(1, k / 6); double fs = 0; int fc = 0; for (int i = 0; i < kf; i++) if (!std::isnan(X[i])) { fs += X[i]; fc++; } double first = fc ? fs / fc : NAN;
    double dmax = -INFINITY, ds = 0; int dc = 0, dz = 0; for (int i = 0; i + 1 < k; i++) { double d = fabs(X[i + 1] - X[i]); if (!std::isnan(d)) { dmax = std::max(dmax, d); ds += d; dc++; if (d == 0) dz++; } }
    int nn = 0; for (int i = 0; i < k; i++) nn += std::isnan(X[i]);
    o[q++] = mean; o[q++] = sd; o[q++] = mn; o[q++] = mx; o[q++] = mx - mn; o[q++] = (last - first) / (hrs * 60.0); o[q++] = (double)nn / k; o[q++] = dc ? dmax : NAN; o[q++] = dc ? ds / dc : NAN; o[q++] = (double)dz / (k - 1); o[q++] = last - mean;
  }
  int run = 0; for (int j = nW - 2; j >= 0; j--) { double d = W[j + 1] - W[j]; if (!std::isnan(d) && d == 0) run++; else if (std::isnan(d)) break; else break; }
  o[q++] = run * (double)step; o[q++] = last;
  for (int lag_min : {15, 30, 60, 120}) { int lag = std::max(1, lag_min / step); o[q++] = last - W[nW - 1 - lag]; }
  int k = std::max(4, 120 / step); const double *X = W + (nW - k); double s = 0, mx = -INFINITY; int c = 0;
  for (int i = 0; i + 2 < k; i++) { double d = fabs((X[i + 2] - X[i + 1]) - (X[i + 1] - X[i])); if (!std::isnan(d)) { s += d; c++; mx = std::max(mx, d); } }
  o[q++] = c ? s / c : NAN; o[q++] = c ? mx : NAN;
}
static void build_x(const Hist &h, int step, const float *raw, float p, float *x) {
  int q = 0; for (int i = 0; i < 27; i++) x[q++] = raw[i]; x[q++] = p;
  double wf[52]; window_feats(h, step, wf); for (int i = 0; i < 52; i++) x[q++] = (float)wf[i];
  // relative features (rel_feats): past-only 24 h median / IQR of glucose
  const int w = 1440 / step, mp = std::max(4, w / 4); std::vector<double> v; roll_past(h, false, w, v); double med = NAN, iqr = NAN;
  if ((int)v.size() >= mp) { std::vector<double> a = v, b = v, c = v; med = quant(a, 0.5); double q1 = quant(b, 0.25), q3 = quant(c, 0.75); iqr = std::max(q3 - q1, 5.0); }
  const int kk = std::max(2, 60 / step); double s = 0, mn = INFINITY, mx = -INFINITY; int c = 0; for (int k = 0; k < kk; k++) { double g = h.G(k); if (!std::isnan(g)) { s += g; c++; mn = std::min(mn, g); mx = std::max(mx, g); } }
  double g0 = h.G(0), mean = c ? s / c : NAN; if (!c) { mn = NAN; mx = NAN; }
  x[q++] = (float)((g0 - med) / iqr); x[q++] = (float)((mean - med) / iqr); x[q++] = (float)((mn - med) / iqr); x[q++] = (float)((mx - med) / iqr); x[q++] = (float)med; x[q++] = (float)iqr;
  x[q++] = step / 15.0f;
  // score history (ctx_feats)
  auto kw = [&](int m) { return std::max(1, m / step); };
  auto rmax = [&](int m) { double r = NAN; for (int k = 0; k < kw(m); k++) { double pv = h.P(k); if (!std::isnan(pv) && (std::isnan(r) || pv > r)) r = pv; } return r; };
  double pm60s = 0; int pm60c = 0; for (int k = 0; k < kw(60); k++) { double pv = h.P(k); if (!std::isnan(pv)) { pm60s += pv; pm60c++; } }
  int rc = 0; for (int k = 0; k < kw(60); k++) rc += h.Rl(k);
  std::vector<double> pv; roll_past(h, true, w, pv); double pmed = NAN, pq90 = NAN; if ((int)pv.size() >= mp) { std::vector<double> a = pv, b = pv; pmed = quant(a, 0.5); pq90 = quant(b, 0.9); }
  x[q++] = (float)rmax(30); x[q++] = (float)rmax(60); x[q++] = (float)(pm60c ? pm60s / pm60c : NAN); x[q++] = (float)rmax(180); x[q++] = (float)rc; x[q++] = (float)pmed; x[q++] = (float)(h.P(0) - pmed); x[q++] = (float)pq90;
}
static double now_us() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static void mem_report(FILE *o) { FILE *f = fopen("/proc/self/status", "r"); char l[256]; while (f && fgets(l, sizeof l, f)) if (!strncmp(l, "VmHWM", 5) || !strncmp(l, "VmRSS", 5) || !strncmp(l, "VmPeak", 6)) fprintf(o, "# %s", l); if (f) fclose(f); }
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s model.bin stream.bin out.csv [features.bin]\n", argv[0]); return 2; }
  if (!load_model(argv[1])) { fprintf(stderr, "model load failed\n"); return 2; }
  FILE *fs = fopen(argv[2], "rb"); FILE *fo = fopen(argv[3], "w"); FILE *ff = argc > 4 ? fopen(argv[4], "wb") : nullptr; if (!fs || !fo) return 2;
  uint8_t step_b; if (fread(&step_b, 1, 1, fs) != 1) return 2; const int step = step_b; s1_state st; s1_init(&st, step); Hist h; bool prev_pass[4] = {false, false, false, false}; int wraps = 0, last_seq = -1;
  fprintf(fo, "seq,flag,valid,p,f,alarm0,alarm1,alarm2,alarm3,pass0,pass1,pass2,pass3,us_total,us_stage1,us_filter\n");
  uint8_t m[9]; while (fread(m, 1, 9, fs) == 9) {
    double t0 = now_us(); int seq = m[0] | (m[1] << 8); if (last_seq >= 0 && seq < last_seq) wraps++; last_seq = seq; int32_t t_min = (seq + 65536 * wraps) * step;
    unsigned graw = m[2] | (m[3] << 8); int flag = m[4] & 1; int fz = m[5] | (m[6] << 8), sv = m[7] | (m[8] << 8); bool valid = graw != 0xFFFF; float g = valid ? graw / 10.0f : NAN_F;
    s1_out o; s1_tick(&st, t_min, g, &o, 1.0f, 0); float raw[27]; memcpy(raw, o.raw, sizeof raw);
    raw[5] = (float)fz; raw[6] = (float)sv; raw[2] = (fz >= 30 - step) ? 1.f : 0.f;                 // the board's counters replace the two unbounded ones
    float p = stage1_p(raw); int rule = (raw[0] > 0 || raw[1] > 0 || raw[2] > 0 || raw[3] > 0);
    h.push(valid ? graw / 10.0 : NAN, valid ? (double)p : NAN, rule); double t1 = now_us();
    float f = NAN_F; bool pass[4] = {false, false, false, false}, alarm[4] = {false, false, false, false}; double t2 = t1;
    if (flag && valid) {
      float x[95]; build_x(h, step, raw, p, x); f = xgb_score(x); t2 = now_us();
      for (int k = 0; k < 4; k++) { pass[k] = f >= M.thr[k]; alarm[k] = pass[k] && prev_pass[k]; }
      if (ff) { fwrite(&seq, 4, 1, ff); fwrite(x, 4, 95, ff); }
    }
    for (int k = 0; k < 4; k++) prev_pass[k] = pass[k];
    double t3 = now_us();
    fprintf(fo, "%d,%d,%d,%.9g,%.9g,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f\n", seq, flag, valid, valid ? p : NAN, f, alarm[0], alarm[1], alarm[2], alarm[3], pass[0], pass[1], pass[2], pass[3], t3 - t0, t1 - t0, t2 - t1);
  }
  mem_report(fo); fclose(fo); if (ff) fclose(ff); return 0;
}
