#!/bin/bash
# Coordinator hold 2026-12-02 ~10:23: no new PLLM GPU step until nemotron_equivalence_20261202_gpu_block.sh has run and exited,
# or until 11:30 KST, whichever comes first.
# Coordinator lifted the hold at 10:49; gate disabled (pgrep -f self-matched other wait loops).
exit 0
STATE=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202/logs/gate-nemotron-seen
while true; do
  if pgrep -f nemotron_equivalence_20261202_gpu_block.sh > /dev/null; then touch $STATE;
  elif [ -f $STATE ]; then echo "$(date -Iseconds) gate: Nemotron block ran and exited"; break; fi
  if [ "$(date +%H%M)" -ge 1130 ]; then echo "$(date -Iseconds) gate: 11:30 reached"; break; fi
  sleep 15
done
