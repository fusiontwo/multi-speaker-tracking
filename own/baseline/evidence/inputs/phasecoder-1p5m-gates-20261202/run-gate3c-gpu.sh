#!/usr/bin/env bash
# Gate 3c suite in ONE short GPU hold (both locks; nvidia-smi logged). Diagnostic arms only.
cd /home/yereum/proj/multi-speaker/own/baseline
ARMS='[{"name":"3c_A_1p5M_lr1e-4_registered","arch":"SMALL","lr":1e-4,"steps":4000},
{"name":"3c_M_6M_arch_scratch_lr1e-4","arch":"MEDIUM","lr":1e-4,"steps":4000},
{"name":"3c_L3_1p5M_lr1e-3_DIAGNOSTIC","arch":"SMALL","lr":1e-3,"steps":4000},
{"name":"3c_L2_1p5M_lr3e-4_DIAGNOSTIC","arch":"SMALL","lr":3e-4,"steps":4000},
{"name":"3c_Z_1p5M_azimuth_only_lr1e-4_DIAGNOSTIC","arch":"SMALL","lr":1e-4,"steps":4000,"w":[1.0,0.0,0.0]}]'
echo "wait $(date -Is)"
flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c "echo lease \$(date -Is); nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_GATE3_OUT=gate3c-gpu.json timeout 1500 nice -n 10 taskset -c 4-7 .artifacts/env/phasecoder-gpu/bin/python -I -B recipes/phasecoder_1p5m_gates_20261202.py gate3c '$(echo $ARMS | tr -d '\n')'"
echo "exit=$? $(date -Is)"
