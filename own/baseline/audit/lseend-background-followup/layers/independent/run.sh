#!/usr/bin/env bash
set -eu
d=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$d/../../../.." && pwd)
case "${1:-replay}" in
  replay) script=audit.py; unit=lseend-independent-layers-bounded-20261203 ;;
  peers) script=peers.py; unit=lseend-independent-layer-peers-20261203 ;;
  *) echo "Use replay or peers" >&2; exit 2 ;;
esac
exec systemd-run --user --unit="$unit" --collect --working-directory="$d" \
  -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=100% -p AllowedCPUs=9 -p Nice=12 -p IOWeight=10 \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OPENBLAS_NUM_THREADS=1 --setenv=OMP_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  --setenv=HF_HUB_OFFLINE=1 /usr/bin/taskset -c 9 "$root/.artifacts/env/lseend-independent/bin/python" -IB "$d/$script"
