#!/usr/bin/env bash
# Gate 3d round 2 (diagnostic): microphone-embedding amplitude x5, K = 8 fixed geometries, and one 30k-step run.
cd /home/yereum/proj/multi-speaker/own/baseline
ARMS='[{"name":"3d2_tile_full_K8","layout":"tile","K":8,"steps":12000},{"name":"3d2_repeat_full_K8","layout":"repeat","K":8,"steps":12000},
{"name":"3d2_tile_full_mpe5","layout":"tile","mpe_scale":5,"steps":12000},{"name":"3d2_repeat_full_mpe5","layout":"repeat","mpe_scale":5,"steps":12000},
{"name":"3d2_tile_full_30k","layout":"tile","steps":30000}]'
echo "wait $(date -Is)"
flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c "echo lease \$(date -Is); nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_GATE3_OUT=gate3d-r2.json timeout 1500 nice -n 10 taskset -c 4-7 .artifacts/env/phasecoder-gpu/bin/python -I -B recipes/phasecoder_1p5m_gates_20261202.py gate3d '$(echo $ARMS | tr -d '\n')'"
echo "exit=$? $(date -Is)"
