#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
cd $REPO_ROOT/firmware_escalation; L=../results/device/escalation_on_board/logs
./build.sh build_full_ctrl sdkconfig -D S1_ESC=0 > $L/build_full_ctrl.log 2>&1
./build.sh build_stage1_esc sdkconfig_stage1 -D S1_VARIANT=stage1 -D S1_ESC=1 > $L/build_stage1_esc.log 2>&1
./build.sh build_stage1_ctrl sdkconfig_stage1 -D S1_VARIANT=stage1 -D S1_ESC=0 > $L/build_stage1_ctrl.log 2>&1
./build.sh build_s2048_esc sdkconfig_s2048 -D S1_VARIANT=stage1 -D S1_ARENA=2048 -D S1_ESC=1 > $L/build_s2048_esc.log 2>&1
./build.sh build_s2048_ctrl sdkconfig_s2048 -D S1_VARIANT=stage1 -D S1_ARENA=2048 -D S1_ESC=0 > $L/build_s2048_ctrl.log 2>&1
./build.sh build_baseline sdkconfig_baseline -D S1_VARIANT=baseline > $L/build_baseline.log 2>&1
echo CHAIN_DONE > $L/builds_done.txt
