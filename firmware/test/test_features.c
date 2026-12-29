// Host (gcc) driver: replays firmware/data/golden_raw.bin through the SAME features.c as the board and writes every row's
// raw features, scaled features, int8 input and timeout flag to the file given as argv[2]. Usage: test_features golden_raw.bin out.bin in_scale in_zp
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../main/features.h"
int main(int argc, char **argv) {
  if (argc < 5) return 2;
  FILE *f = fopen(argv[1], "rb"), *o = fopen(argv[2], "wb"); if (!f || !o) return 3;
  float sc = (float)atof(argv[3]); int zp = atoi(argv[4]); uint32_t ns; fread(&ns, 4, 1, f);
  for (uint32_t k = 0; k < ns; k++) {
    uint32_t step, n; fread(&step, 4, 1, f); fread(&n, 4, 1, f); s1_state st; s1_init(&st, (int)step);
    for (uint32_t r = 0; r < n; r++) {
      int32_t t; float g; fread(&t, 4, 1, f); fread(&g, 4, 1, f); s1_out out; s1_tick(&st, t, g, &out, sc, zp);
      fwrite(out.raw, 4, S1_NIN, o); fwrite(out.scaled, 4, S1_NIN, o); fwrite(out.q, 1, S1_NIN, o); fwrite(&out.timeout_alarm, 1, 1, o);
    }
  }
  fclose(o); return 0;
}
