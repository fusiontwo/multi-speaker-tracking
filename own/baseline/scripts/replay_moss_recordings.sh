#!/usr/bin/env bash
# Keep the native whole-recording decoder and release the CUDA allocator between recordings.
set -euo pipefail
out=${1:?audit output}
mapfile -t pending < <(.venv/bin/python - "$out" <<'PY'
import json,sys
from pathlib import Path
corpus=Path('data_external/aishell4')
result=Path(sys.argv[1])/'moss'
rows=sorted((r for r in json.loads((corpus/'receipt.json').read_text())['files'] if r['file'].endswith('.flac')),key=lambda r:r['frames'])
assert len(rows)==20
print(*(Path(r['file']).stem for r in rows if not (result/(Path(r['file']).stem+'.json')).exists()),sep='\n')
PY
)
for sid in "${pending[@]}"; do
    [[ -n $sid ]] || continue
    bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH="$PWD/.runtime/moss:$PWD" HF_HUB_OFFLINE=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.75 \
      .venv-gpu/bin/python -m evaluation.rebuild.aishell_long data_external/aishell4 "$out/moss" \
      --channel mean --author-inference --batch-size 1 --session "$sid"
done
bash scripts/run_rebuild_guarded.sh .venv/bin/python -m evaluation.rebuild.mandarin \
    data_external/aishell4/test/TextGrid "$out/moss_fresh.json" --score-predictions "$out/moss" --complete --serving-scorer vendor/sglang_omni_metrics
