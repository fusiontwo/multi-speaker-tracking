#!/bin/bash
# PLLM RSL phase B on CPU (no GPU lease): archive pass (read only) + spatial tokens with JAX on CPU.
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
echo "$(date -Iseconds) RSL phase B start"
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 8-11 nice -n 10 env/phasecoder-gpu/bin/python -I -B outputs/phasecoder-llm-20261202/scripts/pllm_rsl.py b
echo "$(date -Iseconds) RSL phase B exit=$?"
