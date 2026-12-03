#!/usr/bin/env bash
set -eu
audit=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$audit/../.." && pwd)
cpus=$(python3 -IB -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')
for install in "${@:-}"; do
    case "$install" in A|B|"") ;; *) exit 2 ;; esac
done
installs=("$@")
if (( ${#installs[@]} == 0 )); then installs=(A B); fi
for install in "${installs[@]}"; do
    envname=phasecoder-gpu
    if [[ $install == B ]]; then envname=phasecoder-resume-b; fi
    # One install at a time. Includes both trajectories, retained Adam trees,
    # legacy/cutoff fixtures, JAX caches and one hour of simultaneous UMA16 capture.
    python3 -IB "$base/tools/training_disk_preflight.py" "$audit" \
        --data 16000000 --checkpoints 600000000 --temporary 2147483648 \
        --reserve 20000000000 --capture-seconds 3600 > "$audit/disk-$install.json"
    systemd-run --user --quiet --collect --wait --pipe \
        -p Nice=15 -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% \
        /usr/bin/taskset -c "$cpus" /usr/bin/env -u XLA_FLAGS \
        CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 \
        "$base/.artifacts/env/$envname/bin/python" -IB "$audit/replay.py" "$install"
done
