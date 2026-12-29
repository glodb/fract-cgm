#!/bin/bash
# usage: build.sh <build_dir> <sdkconfig> [cmake -D options...]
. ~/esp/esp-idf/export.sh > /dev/null 2>&1
B=$1; C=$2; shift 2
idf.py -B $B -D SDKCONFIG=$C "$@" build
