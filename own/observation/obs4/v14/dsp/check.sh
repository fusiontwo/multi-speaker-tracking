#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
gcc -std=c11 -Wall -Wextra -Werror -O3 -fPIC -fstack-usage -shared v14/dsp/route.c -o v14/dsp/libroute.so -lm
python v14/dsp/check.py
