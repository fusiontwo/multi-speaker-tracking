#!/usr/bin/env bash
# Nemotron Strict package for a GPU with >= 23.5 GiB visible to PyTorch (E2 of research_baseline/deep-search-20261201/nemotron.json).
# NOT for this RTX 5080 (16 GB): the script refuses to start below 23.5 GiB. Using another machine needs the user's approval and a
# PROTOCOL.md registration first; nothing here relaxes a criterion (tolerance 0.10, both stacks, all 8 approved conditions).
# It runs the literal model-card command (max_batch_dur at its default 36000) and, on the same GPU, the stored 3000 command, for
# both official stacks (cu13 = A, cu12 = B), AMI Test SDM and AliMeeting Test Far, latencies 30.4 / 1.04 / 0.64 / 0.32 s; then
# compares card vs 3000 outputs (tools/nemo_compare_runs.py) and scores with the official scorer (recipes/nemo_score.py).
# Prerequisites on the target machine (same layout as this package; ROOT = the .artifacts directory):
#   - NeMo (NVIDIA-NeMo/Speech) at 9b3fd8024303b2605990f4d07b86a43c204e32bb in $ROOT/src/nemotron
#   - envs built from locks/environments/nemotron-official-cu13.txt and -cu12.txt into $ROOT/env/nemotron-official-<stack>
#     (official: `uv sync --extra all --extra cu13` / `--extra cu12` in the NeMo checkout)
#   - $ROOT/models/nemotron/Nemotron-3-Diarization.nemo with the sha256 of locks/hub.json (nemotron entry)
#   - the stored manifests .artifacts/outputs/nemo-official-cu13-<sdm|ali-far>-<lat>/audio.jsonl and the audio / forced-alignment
#     RTTMs they name (paths are rewritten under the new ROOT by this script)
#   bash recipes/nemotron_card_e2_24gb.sh [OUTROOT]
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
ROOT=$(readlink -f "$base/.artifacts")
OUTROOT=${1:-$ROOT/outputs/nemotron-card-e2-$(date +%Y%m%d)}
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUTROOT"
visible=$("$ROOT/env/nemotron-official-cu13/bin/python" -c 'import torch; print(torch.cuda.mem_get_info()[1] / 2**30)')
python3 -c "import sys; sys.exit(0 if float('$visible') >= 23.5 else 1)" || { echo "GPU shows $visible GiB < 23.5 GiB: refused"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$OUTROOT/gpu.csv"
expected=$(python3 -c "import json; d=json.load(open('$base/locks/hub.json'))['nemotron']; print(next(v['sha256'] for k, v in d['files'].items() if k.endswith('.nemo')))" 2>/dev/null || true)
actual=$(sha256sum "$ROOT/models/nemotron/Nemotron-3-Diarization.nemo" | cut -d' ' -f1)
[ -n "$expected" ] && [ "$expected" = "$actual" ] || { echo "checkpoint sha256 $actual does not match locks/hub.json ($expected): refused"; exit 3; }
git -C "$ROOT/src/nemotron" rev-parse HEAD | grep -qx 9b3fd8024303b2605990f4d07b86a43c204e32bb || { echo "NeMo is not at 9b3fd80: refused"; exit 4; }
declare -A LAT=([30.4]="340 40 40 300" [1.04]="9 4 264 222" [0.64]="6 2 264 222" [0.32]="3 1 264 222")
for stack in cu13 cu12; do
  PY=$ROOT/env/nemotron-official-$stack/bin/python
  for ch in sdm ali-far; do
    for lat in 30.4 1.04 0.64 0.32; do
      read -r C R F U <<< "${LAT[$lat]}"
      src=$ROOT/outputs/nemo-official-cu13-$ch-$lat/audio.jsonl
      for mode in card b3000; do
        out=$OUTROOT/$stack-$ch-$lat-$mode
        [ -f "$out/score.json" ] && continue
        mkdir -p "$out"
        python3 - "$src" "$out" <<'EOF'
import json, os, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
with (out/'audio.jsonl').open('w') as f:
    for line in src.read_text().splitlines():
        row = json.loads(line)
        audio = Path(os.path.realpath(row['audio_filepath']))
        assert audio.exists(), audio
        row['audio_filepath'] = str(audio)
        f.write(json.dumps(row) + '\n')
EOF
        extra=(); [ $mode = b3000 ] && extra=(max_batch_dur=3000)
        "$PY" "$ROOT/src/nemotron/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py" \
          model_path="$ROOT/models/nemotron/Nemotron-3-Diarization.nemo" dataset_manifest="$out/audio.jsonl" batch_size=32 collar=0 \
          ignore_overlap=false precision=bf16 compile_encoder=false chunk_left_context=0 spkcache_len=264 chunk_len=$C \
          chunk_right_context=$R fifo_len=$F spkcache_update_period=$U "${extra[@]}" out_rttm_dir="$out/rttm" \
          out_preds_tensors="$out/predictions.pt" > "$out/inference.log" 2>&1
        "$PY" "$base/recipes/nemo_score.py" "$out" > "$out/score.log" 2>&1
      done
      "$PY" "$base/tools/nemo_compare_runs.py" compare "$OUTROOT/$stack-$ch-$lat-b3000" "$OUTROOT/$stack-$ch-$lat-card" \
        --json "$OUTROOT/$stack-$ch-$lat-compare.json" || true
    done
  done
done
echo "done: $OUTROOT (bring back the folder; Strict judgement follows the existing A/B, tolerance and audit procedure)"
