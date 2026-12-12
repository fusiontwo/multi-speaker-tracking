#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
base=$(cd -- "$here/../../.." && pwd -P)
case "$1" in counts|features|readout|verify) ;; *) exit 2 ;; esac
exec systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=0 -p AllowedCPUs=14-15 \
  timeout -k 10 900 taskset -c 14,15 nice -n 10 env CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu \
  JAX_ENABLE_COMPILATION_CACHE=false XLA_FLAGS='--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1' \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 \
  "$base/.artifacts/env/phasecoder-gpu/bin/python" -I -B "$here/$1.py"
