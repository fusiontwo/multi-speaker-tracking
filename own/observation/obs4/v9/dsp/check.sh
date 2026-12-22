#!/bin/bash
set -eu
cd "$(dirname "$0")"/../..
source env.sh
export TMPDIR="$PWD/v9/dsp"
cc -std=c11 -pedantic -Wall -Wextra -Werror -Wvla -O3 -ffp-contract=off -fstack-usage -fPIC -shared v9/dsp/spatial.c -lm -o v9/dsp/libspatial.so
python -u v9/dsp/check.py
