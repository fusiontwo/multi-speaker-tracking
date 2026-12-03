#!/usr/bin/env bash
# Matched expected per-array exposure, two sequential independent diagnostics.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
gates="$base/.artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates"
for k in 2 4; do
    steps=$((12000 * k))
    name=rotation-exposure-K$k
    json_name="gate3-exposure-k$k.json"
    config=$(printf '[{"name":"%s","geom":"rotated_circle","K":%d,"layout":"repeat","steps":%d}]' "$name" "$k" "$steps")
    flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -euc '
        base=$1; gates=$2; json_name=$3; config=$4
        name=${json_name%.json}
        python3 -B tools/training_disk_preflight.py "$gates" --data 0 --checkpoints 0 --temporary 80000000 --reserve 31000000000 --capture-seconds 1200
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
        (( free >= 4000 ))
        [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]
        [[ ! -e "$gates/$json_name" ]]
        date -Is
        nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv -l 3 > "$gates/$name-gpu.csv" &
        monitor=$!
        trap "kill $monitor 2>/dev/null || true; date -Is" EXIT
        export XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0"
        export P15_GATE3_OUT=$json_name
        timeout 1200 taskset -c 4-7 nice -n 10 .artifacts/env/phasecoder-gpu/bin/python -IB recipes/phasecoder_1p5m_gates_20261202.py gate3d "$config"
        cp "$gates/$json_name" "$base/evidence/inputs/phasecoder-1p5m-gates-20261202/$json_name"
    ' _ "$base" "$gates" "$json_name" "$config" > "$gates/$name.log" 2>&1
done
