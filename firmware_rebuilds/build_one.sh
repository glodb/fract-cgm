#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# usage: build_one.sh <tree>   (builds the full test firmware at 240 MHz from sdkconfig.defaults, exactly as the original build)
. ~/esp/esp-idf/export.sh > /dev/null 2>&1
cd $REPO_ROOT/firmware_rebuilds/$1 && idf.py -B build build
