#!/bin/bash
# PhaseCoder spatial LLM with the OFFICIAL backbone google/gemma-3n-E4B-it - commands for the day the Gemma licence is accepted
# by the user on Hugging Face. NOT RUN (2026-12-02: HTTP 403). Nothing here bypasses the licence.
# Architecture (projector, BSA/spatial/ESA placement, LoRA, label mask) is scripts/pllm_gemma3n.py, verified on a random tiny
# Gemma3n (gemma/verify-tiny-gemma3n.json) and dry-run trained/evaluated (gemma/tiny-dryrun/).
# Resource estimate (gemma/gemma3n-resource-estimate.json): E4B bf16 needs ~11.4 GiB with the per-layer embeddings (PLE) on CPU
# -> EXCLUSIVE lease only (does not fit the 11 GiB L lease); ~5.1 GPU-h at our reduced plan, ~28 GPU-h at the paper's 11k steps.
set -euo pipefail
B=/home/yereum/proj/multi-speaker/own/baseline
A=$B/.artifacts
O=$A/outputs/phasecoder-llm-20261202
REPO=google/gemma-3n-E4B-it
export HTTPS_PROXY=http://127.0.0.1:8899

step=${1:-help}
case $step in
check)        # 0. access (expect 200) and the revision to pin (the paper names no revision: record the one used)
  TOK=$(cat ~/.cache/huggingface/token)
  curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $TOK" https://huggingface.co/$REPO/resolve/main/config.json
  curl -s -H "Authorization: Bearer $TOK" https://huggingface.co/api/models/$REPO | python3 -I -c "import json,sys;d=json.load(sys.stdin);print(d['sha'], d.get('gated'))"
  ;;
download)     # 1. pinned download (needs ~16 GB + the 20 GB floor free); usage: gemma_when_licensed.sh download <sha>
  SHA=$2; D=$O/model/gemma-3n-E4B-it@${SHA:0:8}; mkdir -p $D
  free=$(df --output=avail -B1 / | tail -1); [ "$free" -gt 40000000000 ] || { echo "free disk $free < 40 GB: stop"; exit 1; }
  TOK=$(cat ~/.cache/huggingface/token)
  for f in $(curl -s -H "Authorization: Bearer $TOK" https://huggingface.co/api/models/$REPO/revision/$SHA | python3 -I -c "import json,sys;print(' '.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']))"); do
    curl -sSL --fail -H "Authorization: Bearer $TOK" https://huggingface.co/$REPO/resolve/$SHA/$f -o $D/$f
  done
  (cd $D && sha256sum *.safetensors > sha256.txt)
  ;;
smoke)        # 2. real-weight smoke (EXCLUSIVE lease, <= 30 min): BSA/ESA ids from the tokenizer, 2 baseline generations
  D=$2
  cd $A && flock large-gpu.lock flock dicow-second-gpu.lock timeout 1800 env HF_HUB_OFFLINE=1 \
    taskset -c 8-11 nice -n 10 env/dixtral-gpu/bin/python -I -B $O/scripts/pllm_gemma3n.py eval --model-dir $D --ple-on-cpu \
    --split test --limit 2 --max-new 128 --out $O/gemma/real-smoke/baseline-test-limit2.jsonl
  ;;
train)        # 3. training (register in PROTOCOL.md first; same plan.json as the substitute unless re-registered); segments
  D=$2        #    of <= 55 min, rerun this step until gemma-train/resume.pt has state.done
  cd $A && flock large-gpu.lock flock dicow-second-gpu.lock timeout 3500 env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    taskset -c 8-11 nice -n 10 env/dixtral-gpu/bin/python -I -B $O/scripts/pllm_gemma3n.py train --model-dir $D --ple-on-cpu \
    --plan $O/plan.json --max-minutes 50 --out $O/gemma-train
  ;;
eval)         # 4. evaluation in chunks of 400 examples (one <= 30-min EXCLUSIVE hold each): untuned Gemma (baseline, no
  D=$2        #    spatial block) and the SFT checkpoint, synthetic test and RSL QA (2048 examples each)
  for split in test rsl; do for cond in baseline sft; do for off in 0 400 800 1200 1600 2000; do
    extra=""; [ $cond = sft ] && extra="--ckpt $O/gemma-train/resume.pt"
    cd $A && flock large-gpu.lock flock dicow-second-gpu.lock timeout 1800 env HF_HUB_OFFLINE=1 taskset -c 8-11 nice -n 10 \
      env/dixtral-gpu/bin/python -I -B $O/scripts/pllm_gemma3n.py eval --model-dir $D --ple-on-cpu --split $split $extra \
      --offset $off --limit 400 --out $O/gemma-eval/$cond-$split-$off.jsonl
  done; cat $O/gemma-eval/$cond-$split-*.jsonl > $O/gemma-eval/$cond-$split.jsonl; done; done
  # scoring: copy the four jsonl files to eval/ under new condition names (gemma_baseline, gemma_sft) and run
  # env/dixtral/bin/python -I -B scripts/pllm_score.py <test|rsl> gemma_baseline gemma_sft
  # python3 -I -B scripts/pllm_score_independent.py <test|rsl> gemma_baseline gemma_sft
  ;;
*) sed -n 2,9p $0 ;;
esac
