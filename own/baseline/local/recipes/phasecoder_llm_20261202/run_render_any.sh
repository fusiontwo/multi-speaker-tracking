#!/bin/bash
# PLLM render of one split under whichever GPU lease frees first: S (<= 2.5 GiB, JAX fraction 0.16) or L (cap 11 GiB; the render
# uses ~1.4 GiB). Non-blocking attempts every 10 s; the lease is held only for the render itself.
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
split=$1
CMD="taskset -c 8-11 nice -n 10 env/phasecoder-gpu/bin/python -I -B outputs/phasecoder-llm-20261202/scripts/pllm_render.py --split $split"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "$(date -Iseconds) START render $split (S or L lease, first free)"
while true; do
  for L in dicow-second-gpu.lock large-gpu.lock; do
    flock -n $L bash -c "echo \$(date -Iseconds) lease $L acquired; $CMD; echo \$(date -Iseconds) END render $split exit=\$?" && exit 0
  done
  sleep 10
done
