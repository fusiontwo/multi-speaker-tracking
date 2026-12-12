#!/bin/bash
# Coordinator chain (2026-12-02 16:0x): start the prepared PLLM evaluation as soon as the training driver exits with training complete,
# so the evaluation finishes before the disk floor (RECOVER-16 probe fills ~3.7 GB/h). Order: sft:test first (main result).
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
while kill -0 686967 2>/dev/null; do sleep 15; done
if grep -q training_complete $O/logs/train.jsonl; then
  echo "$(date -Iseconds) chain: training complete -> run_eval.sh sft:test baseline:test sft:rsl baseline:rsl"
  bash $O/scripts/run_eval.sh sft:test baseline:test sft:rsl baseline:rsl
  echo "$(date -Iseconds) chain: run_eval.sh finished"
else
  echo "$(date -Iseconds) chain: driver ended WITHOUT training_complete; no evaluation started"
fi
