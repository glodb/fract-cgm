#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# flashes each frequency build before each repeat (3 repeats x 80/160/240 MHz), then measures with latency_collect.py
cd $REPO_ROOT; F=results/device/final_device; . ~/esp/esp-idf/export.sh > /dev/null 2>&1
until grep -q ALL_BUILT $F/logs/builds.txt 2>/dev/null; do sleep 15; done
grep -q FAIL $F/logs/builds.txt && { echo "BUILD FAILED" >> $F/logs/measure.log; exit 1; }
for rep in 1 2 3; do for MHZ in 240 160 80; do
  B=firmware_rebuilds/final_src/build_full$MHZ
  (cd $B && python -m esptool --chip esp32s3 -p /dev/ttyACM0 -b 460800 --before default_reset --after hard_reset write_flash @flash_args > $REPO_ROOT/$F/logs/flash_${MHZ}_rep$rep.log 2>&1); sleep 2
  .venv/bin/python $F/latency_collect.py ${MHZ}MHz $rep $MHZ >> $F/logs/measure.log 2>&1 || echo "FAILED ${MHZ} rep$rep" >> $F/logs/measure.log
done; done; echo ALL_MEASURED >> $F/logs/measure.log
