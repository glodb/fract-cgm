#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# cross-compile for the phone (arm64, static, no root, no NDK): zig 0.13.0 (downloaded to phone_tools/, not part of the repo)
cd $REPO_ROOT/phone_cli; Z=../phone_tools/zig/zig-linux-x86_64-0.13.0/zig; S=../firmware_escalation/main; mkdir -p build
$Z cc -target aarch64-linux-musl -O2 -c -iquote $S $S/features.c -o build/features_arm64.o && $Z c++ -target aarch64-linux-musl -O2 -std=c++17 -static -iquote $S phone_filter.cpp build/features_arm64.o -o build/phone_filter
$Z objcopy --strip-all build/phone_filter build/phone_filter_stripped
