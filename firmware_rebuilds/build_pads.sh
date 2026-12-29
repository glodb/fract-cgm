#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# builds the Step 5 source with S1_PAD = each value, archives bin/elf/flash files per value (one build dir, incremental)
. ~/esp/esp-idf/export.sh > /dev/null 2>&1
cd $REPO_ROOT/firmware_rebuilds/exp_shift; A=$REPO_ROOT/firmware_rebuilds/exp_artifacts; mkdir -p $A
for N in "$@"; do
  idf.py -B build -D S1_PAD=$N build > $REPO_ROOT/results/device/escalation_on_board/latency_cause/logs/build_pad$N.log 2>&1 || { echo "BUILD FAIL $N" >> $A/status; continue; }
  mkdir -p $A/pad$N; cp build/fract_stage1.bin build/fract_stage1.elf build/fract_stage1.map build/bootloader/bootloader.bin build/partition_table/partition-table.bin $A/pad$N/; echo "built $N" >> $A/status
done; echo ALL_BUILT >> $A/status
