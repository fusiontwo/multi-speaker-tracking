#!/usr/bin/env bash
# Gate 3c replication: 3 seeds x {full 1/1/0.5, azimuth-only} + curriculum (azimuth-only 3000 steps, then 1/1/0.5), 8000 steps.
cd /home/yereum/proj/multi-speaker/own/baseline
ARMS='[{"name":"3c_full_s1","w":[1,1,0.5],"seed":1,"steps":8000},{"name":"3c_azonly_s1","w":[1,0,0],"seed":1,"steps":8000},
{"name":"3c_full_s2","w":[1,1,0.5],"seed":2,"steps":8000},{"name":"3c_azonly_s2","w":[1,0,0],"seed":2,"steps":8000},
{"name":"3c_full_s3","w":[1,1,0.5],"seed":3,"steps":8000},{"name":"3c_azonly_s3","w":[1,0,0],"seed":3,"steps":8000},
{"name":"3c_curriculum_az3000_then_full_s1","w":[1,0,0],"w_after":[1,1,0.5],"switch":3000,"seed":1,"steps":8000}]'
echo "wait $(date -Is)"
flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c "echo lease \$(date -Is); nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_GATE3_OUT=gate3c-seeds.json timeout 1500 nice -n 10 taskset -c 4-7 .artifacts/env/phasecoder-gpu/bin/python -I -B recipes/phasecoder_1p5m_gates_20261202.py gate3c '$(echo $ARMS | tr -d '\n')'"
echo "exit=$? $(date -Is)"
