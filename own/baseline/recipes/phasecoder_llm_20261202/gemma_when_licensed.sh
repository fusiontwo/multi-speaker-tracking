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

PYTHON=$A/env/dixtral-gpu/bin/python
DRIVER=$O/scripts/pllm_gemma_run.py
step=${1:-help}
usage() {
  echo "Usage: bash gemma_when_licensed.sh check | download FULL_REVISION | {smoke,train,eval,controls,rotation} SNAPSHOT_DIR"
  echo "GEMMA_RUN_ID defaults to main. Reuse it to resume the same run."
}

case $step in
check|download)
  # The account token stays within the HF client process. The download revision must be an immutable commit.
  "$A/env/dixtral-gpu/bin/python" -I -B - "$step" "$REPO" "${2-}" "$O/model" "$O/scripts" <<'PYHF'
import re
import sys
from pathlib import Path

import requests
from huggingface_hub import HfApi, get_token, snapshot_download

step, repo, revision, parent, scripts = sys.argv[1:]
sys.path.insert(0, scripts)
import pllm_gemma_run as run
if step == "download" and not re.fullmatch("[0-9a-f]{40}", revision):
    sys.exit("Supply a full 40-character revision for download.")
token = get_token()
if not token:
    sys.exit("No Hugging Face token available.")
api = HfApi(token=token)
api.whoami()
info = api.model_info(repo, revision=revision or "main", files_metadata=True)
print("revision", info.sha, "gate", info.gated, flush=True)
url = f"https://huggingface.co/{repo}/resolve/{info.sha}/config.json"
r = requests.get(url, headers={"Authorization": "Bearer " + token}, timeout=20)
print("config.json", r.status_code, r.headers.get("x-error-code", ""), flush=True)
if not r.ok:
    sys.exit("Account access check failed.")
if step == "download":
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    files = [f for f in info.siblings if f.rfilename.endswith(
        (".json", ".safetensors", ".model", ".jinja"))]
    if info.sha != revision or not files or any(f.size is None or f.size < 0 for f in files):
        sys.exit("Missing immutable revision or file sizes.")
    sizes = {f.rfilename: f.size for f in files}
    if "config.json" not in sizes or not any(n.endswith(".safetensors") for n in sizes):
        sys.exit("Incomplete E4B file list.")
    folder = parent / f"gemma-3n-E4B-it@{revision}"
    with run.exclusive(folder):
        if (folder / "licensed-snapshot.json").exists():
            run.revision(folder)
            print(folder, flush=True)
            sys.exit(0)
        run.preflight("download", folder, sum(sizes.values()), max(sizes.values()))
        snapshot_download(repo, revision=revision, token=token, local_dir=folder,
                          allow_patterns=list(sizes), max_workers=1)
        if any((folder/name).stat().st_size != size for name, size in sizes.items()):
            sys.exit("Incomplete download.")
        entries = {}
        for f in files:
            path = folder / f.rfilename
            digest = run.sha(path)
            if f.lfs and digest != f.lfs.sha256:
                sys.exit(f"Snapshot content differs from Hub metadata: {f.rfilename}")
            entries[f.rfilename] = dict(size=f.size, mtime_ns=path.stat().st_mtime_ns, sha256=digest)
        run.install(folder / "licensed-snapshot.json", run.encoded(dict(repo=repo, revision=revision, files=entries)))
        print(folder, flush=True)
PYHF
  ;;
smoke|train|eval|controls|rotation)
  D=${2:?supply the pinned E4B snapshot directory}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
  rev=$("$PYTHON" -I -B "$DRIVER" revision "$D")
  tag=${GEMMA_RUN_ID:-main}
  [[ $tag =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || { echo "Invalid GEMMA_RUN_ID" >&2; exit 2; }
  run="$O/gemma-runs/$rev/$tag"
  mkdir -p "$run/tmp"
  export TMPDIR="$run/tmp"
  hold() {
    local seconds=$1
    shift
    flock "$A/large-gpu.lock" flock "$A/dicow-second-gpu.lock" timeout "$seconds" \
      taskset -c 8-11 nice -n 10 "$PYTHON" -I -B "$O/scripts/pllm_gemma3n.py" "$@"
  }
  case $step in
    smoke)
      hold 1800 eval --licensed --model-dir "$D" --ple-on-cpu --split test --limit 2 --max-new 128 \
        --out "$run/smoke/baseline-test-limit2.jsonl"
      ;;
    train)
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      hold 3500 train --licensed --model-dir "$D" --ple-on-cpu --plan "$O/plan.json" --max-minutes 50 --out "$run/train"
      ;;
    eval|controls|rotation)
      "$PYTHON" -I -B "$DRIVER" "$step" "$run" "$D"
      ;;
  esac
  ;;
help|-h|--help) usage ;;
*) usage >&2; exit 2 ;;
esac
