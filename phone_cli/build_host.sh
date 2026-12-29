#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(git rev-parse --show-toplevel)}"  # run inside the repository, or set REPO_ROOT
# x86 build for checking the program on the PC (same source)
cd $REPO_ROOT/phone_cli; S=../firmware_escalation/main
gcc -O2 -c -iquote $S $S/features.c -o /tmp/features_host.o && g++ -O2 -std=c++17 -iquote $S phone_filter.cpp /tmp/features_host.o -o /tmp/phone_filter_host -lm
