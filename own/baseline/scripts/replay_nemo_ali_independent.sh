#!/usr/bin/env bash
# Replay all three paper latencies in the alternate installation at batch one and reverse meeting order.
set -euo pipefail
results=${1:?independent results directory}
inputs=${2:?verified AliMeeting Near inputs}
overlay=${3:?alternate Python dependency directory}
python=.runtime/repro16-diarizen/bin/python
weights=checkpoints/nemotron3_diarization/Nemotron-3-Diarization.nemo
mkdir -p "$results"
exec 9>"$results/.replay.lock"
flock --nonblock 9 || { echo "An independent replay is already using $results" >&2; exit 1; }
"$python" - "$inputs" "$results" <<'PY'
import hashlib,json,sys
from pathlib import Path
inputs,out=map(Path,sys.argv[1:])
src=inputs/'manifest.jsonl'
proof=json.loads((inputs/'input_receipt.json').read_text())
records=src.read_bytes().splitlines(keepends=True)
if (proof['microphone']!='ali-near' or len(records)!=20 or hashlib.sha256(src.read_bytes()).hexdigest()!=proof['manifest_sha256']
        or {Path(json.loads(line)['rttm_filepath']).stem for line in records}!=set(proof['recordings'])):
    raise ValueError('Wrong AliMeeting Near input')
dest=out/'reverse_manifest.jsonl'
content=b''.join(row.rstrip(b'\r\n')+b'\n' for row in reversed(records))
if dest.exists():
    if dest.read_bytes()!=content:raise ValueError('Changed independent input order')
else:dest.write_bytes(content)
PY
manifest="$results/reverse_manifest.jsonl"
for latency in 30.4 1.04 0.32; do
    dest="$results/ali-near_$latency"
    while [[ ! -s "$dest/author.log" ]] || ! rg -q 'Exit status: 0' "$dest/author.log"; do
        if [[ -e "$dest" ]]; then
            failed=$(mktemp -d "$results/ali-near_$latency.attempt.XXXXXXXX")
            mv -T "$dest" "$failed/model"
        fi
        code=0
        bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH="$overlay:.runtime/nemotron_nemo" HF_HUB_OFFLINE=1 PYTHONHASHSEED=23 \
            "$python" -m baselines.nemotron3_diarization.evaluate_nemo vendor/nemo_speech "$weights" "$manifest" "$dest" \
            --buffer "$latency" --batch-size 1 --max-batch-duration 2500 --preserve-order || code=$?
        if ((code!=0 && code!=75)); then exit "$code"; fi
        if ((code==75)); then sleep 30; fi
    done
    if [[ ! -s "$dest/score.json" ]]; then
        bash scripts/run_rebuild_guarded.sh .venv/bin/python -m evaluation.rebuild.nemo_native_score "$manifest" "$dest" "$dest/score.json" --expected 20
    fi
done
