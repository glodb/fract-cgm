#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# runs the phone program on the Redmi Note 14 Pro over adb (USB), from /data/local/tmp, 3 repeats x 5 golden series, default scheduling and pinned to the two big cores (cpu6-7); pulls results to results/phone/run_<mode>_rep<N>/
cd $REPO_ROOT; A=phone_tools/pt/platform-tools/adb; D=/data/local/tmp/fract_phone
for mode in default big; do for rep in 1 2 3; do
  R=results/phone/run_${mode}_rep$rep; mkdir -p $R; PRE=""; [ $mode = big ] && PRE="taskset c0"
  for k in 0 1 2 3 4; do $A shell "cd $D && $PRE ./phone_filter model.bin stream_s$k.bin out_s$k.csv feat_s$k.bin" || echo "FAILED $mode $rep $k"; $A pull $D/out_s$k.csv $R/ > /dev/null; $A pull $D/feat_s$k.bin $R/ > /dev/null; done
  sleep 3
done; done; echo DONE
