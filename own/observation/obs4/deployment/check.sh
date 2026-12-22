#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source env.sh
export TMPDIR="$PWD/.cache"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
    uname -m
    lscpu | head -18
    for exe in gcc g++ cmake clang arm-none-eabi-gcc aarch64-linux-gnu-gcc hexagon-clang hexagon-sim xt-clang xcc adb qnn-net-run snpe-net-run; do
        command -v "$exe" || echo "$exe unavailable on PATH"
    done
    gcc --version | head -1
    ls /sys/class/remoteproc/ || true
    ls /dev/*dsp* /dev/*rpc* || true
    cat /proc/asound/cards || true
    cat /proc/asound/card4/stream0 || true
    python -c 'import importlib.util as u; print({k:bool(u.find_spec(k)) for k in ["onnx","onnxruntime","tflite_runtime","executorch","qti","torch"]})'
} > deployment/environment.txt 2>&1
: > deployment/vectorized.txt
gcc -std=c11 -O3 -fPIC -shared -ffp-contract=off -Wall -Wextra -Werror -fstack-usage \
  -fopt-info-vec-optimized=deployment/vectorized.txt -o deployment/libscout.so deployment/scout.c -lm
python deployment/check.py
