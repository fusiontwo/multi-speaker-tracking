#!/usr/bin/env bash
# Gate 3d: random geometry per example (anechoic, C = 4): release layout (repeat) vs consistent layout (tile), registered loss
# and azimuth-only; 6M architecture from scratch with repeat as reference. 12000 steps each, one hold, both locks.
cd /home/yereum/proj/multi-speaker/own/baseline
ARMS='[{"name":"3d_repeat_full","layout":"repeat","steps":12000},{"name":"3d_tile_full","layout":"tile","steps":12000},
{"name":"3d_repeat_azonly","layout":"repeat","w":[1,0,0],"steps":12000},{"name":"3d_tile_azonly","layout":"tile","w":[1,0,0],"steps":12000},
{"name":"3d_6M_repeat_full","arch":"MEDIUM","layout":"repeat","steps":12000}]'
echo "wait $(date -Is)"
flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c "echo lease \$(date -Is); nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_GATE3_OUT=gate3d.json timeout 1500 nice -n 10 taskset -c 4-7 .artifacts/env/phasecoder-gpu/bin/python -I -B recipes/phasecoder_1p5m_gates_20261202.py gate3d '$(echo $ARMS | tr -d '\n')'"
echo "exit=$? $(date -Is)"
