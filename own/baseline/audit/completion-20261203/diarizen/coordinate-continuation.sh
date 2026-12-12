#!/bin/bash
# Run the staged, RAM-only continuation only while the original meeting is suspended.
set -euo pipefail
primary=diarizen-v2-aishell4-full-cpu
helper=diarizen-aishell4-resume-segmentation-1203
native=audit/diarizen-v2-followup/full-meeting/L_R004S06C01
original=$(systemctl --user show "$helper" -p InvocationID --value)
[[ -n $original ]]
while systemctl --user is-active --quiet "$helper"; do
    [[ $(systemctl --user show "$helper" -p InvocationID --value) == "$original" ]] || exit 0
    if [[ -s "$native/stages.json" && -s "$native/release/score.json" && -s "$native/comparison/score.json" ]]; then
        python3 -IB - "$native" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
for side in ('release','comparison'):
    d=root/side
    inference=json.loads((d/'inference.json').read_bytes())
    score=json.loads((d/'score.json').read_bytes())
    receipt=(d/inference['attempt']/'receipt.json').read_bytes()
    assert hashlib.sha256(receipt).hexdigest()==inference['receipt_sha256']==score['inference_receipt_sha256']
    assert hashlib.sha256((d/inference['attempt']/'hyp.rttm').read_bytes()).hexdigest()==score['rttm_sha256']
PY
        systemctl --user stop "$helper"
        exit 0
    fi
    state=$(systemctl --user show "$primary" -p FreezerState --value)
    extra=$(systemctl --user show "$helper" -p FreezerState --value)
    if [[ $state == frozen && $extra == frozen ]]; then systemctl --user thaw "$helper"; fi
    if [[ $state == running && $extra == running ]]; then systemctl --user freeze "$helper"; fi
    sleep 30
done
