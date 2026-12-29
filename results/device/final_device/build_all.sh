#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# builds the committed escalation firmware (git 3d8b2d0) from a clean copy, fresh sdkconfig per build (from sdkconfig.defaults [+ f160/f80])
. ~/esp/esp-idf/export.sh > /dev/null 2>&1
cd $REPO_ROOT/firmware_rebuilds/final_src; L=$REPO_ROOT/results/device/final_device/logs
b() { n=$1; shift; idf.py -B build_$n "$@" build > $L/build_$n.log 2>&1 && echo "built $n" >> $L/builds.txt || echo "FAIL $n" >> $L/builds.txt; }
rm -f $L/builds.txt
b full240 -D SDKCONFIG=sdkconfig_full240 -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults" -D S1_ESC=1
b full160 -D SDKCONFIG=sdkconfig_full160 -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.f160" -D S1_ESC=1
b full80  -D SDKCONFIG=sdkconfig_full80  -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.f80"  -D S1_ESC=1
b stage1_16k -D SDKCONFIG=sdkconfig_s16k -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults" -D S1_VARIANT=stage1 -D S1_ESC=1
b stage1_2k  -D SDKCONFIG=sdkconfig_s2k  -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults" -D S1_VARIANT=stage1 -D S1_ARENA=2048 -D S1_ESC=1
b baseline   -D SDKCONFIG=sdkconfig_base -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults" -D S1_VARIANT=baseline
echo ALL_BUILT >> $L/builds.txt
