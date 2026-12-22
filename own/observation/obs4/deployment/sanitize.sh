#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/.cache"
mkdir -p "$TMPDIR"
gcc -std=c11 -O1 -fno-omit-frame-pointer -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all \
    -Wall -Wextra -Werror deployment/scout.c deployment/smoke.c -lm -o deployment/smoke
deployment/smoke
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only -x c++ deployment/scout.h
echo 'ASan, UBSan, C++17 header: pass'
