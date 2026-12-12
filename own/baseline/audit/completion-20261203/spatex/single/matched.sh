#!/bin/bash
set -euo pipefail
root=audit/completion-20261203/spatex/single
out=.artifacts/outputs/spatex-fixed4-single-radial-20261203
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORIO_USE_FFMPEG_VERSION=5
py=.artifacts/env/spatex-train-gpu/bin/python
exec 7<.artifacts/large-gpu.lock
flock -x 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -x 8
if ! python3 - "$root" <<'CHECK'
from pathlib import Path
import sys,json,hashlib,os
p=Path(sys.argv[1]); receipt=p/'matched-routing.json'
if not receipt.exists(): sys.exit(1)
binding=json.loads(receipt.read_bytes())
if (os.environ.get('SPATEX_REUSE_MATCHED_ROUTING')=='1'
        and binding.get('arms')==['single','paired','corrected']):
    sys.exit(0)
sys.exit(not all(hashlib.sha256((p/file).read_bytes()).hexdigest()==binding[key] for file,key in [('matched.py','code'),('functional.py','helper'),('matched-registration.md','design')]))
CHECK
then bash "$root/check_matched.sh"; fi
run_slices() {
    local slice arm folder
    for slice in "$@"; do
        for arm in single paired corrected; do
            folder="$out/matched-supervision/$arm/one"
            if [[ -s "$folder/checkpoint.pt" && -s "$folder/progress.json" ]] &&
                python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["stage_step"] < int(sys.argv[2]))' "$folder/progress.json" "$slice"; then
                continue
            fi
            taskset -c 4,5 "$py" -IB "$root/matched.py" "$arm" one 128 --save-until "$slice"
        done
    done
}
if [[ ${BASELINE_WORKER_UNIT:-} == baseline-dec05-g7 ]]; then
    run_slices 1 4
fi
release_control() {
if [[ ! -f "$out/functional/release/done.json" ]]; then
    taskset -c 4,5 "$py" -IB "$root/functional.py" release
fi
python3 - "$out/functional/release/done.json" <<'PY'
import sys,json
a=json.load(open(sys.argv[1]))
if min(a['fresh_joint'],a['fresh_quiet'])<12: raise SystemExit('Released checkpoint failed fixture control')
PY
}
if [[ ${SPATEX_REUSE_MATCHED_ROUTING:-0} != 1 ]]; then release_control; fi

if [[ ${BASELINE_WORKER_UNIT:-} == baseline-dec05-g7 ]]; then
    run_slices 16 48 96
fi

for stage in one four levels natural; do
    pass=false
    for stop in 128 384 768 1280 1896; do
        for arm in single paired corrected; do
            dest="$out/matched-supervision/$arm/$stage/eval-$stop.json"
            if [[ ! -f "$dest" ]]; then
                if taskset -c 4,5 "$py" -IB "$root/matched.py" "$arm" "$stage" "$stop"; then
                    :
                else
                    rc=$?
                    if [[ $rc == 72 && -s "$out/matched-supervision/$arm/$stage/budget.json" ]]; then
                        break 3
                    fi
                    exit "$rc"
                fi
            fi
            python3 - "$dest" "$root" "$arm" "$stage" "$stop" <<'PY'
from pathlib import Path
import hashlib,json,sys
result,root,arm,stage,step=sys.argv[1:]
d=json.loads(Path(result).read_bytes())
assert d['step']==int(step) and d['binding']['arm']==arm and d['binding']['stage']==stage
for name,key in [('matched.py','script'),('matched-registration.md','protocol')]:
    assert hashlib.sha256((Path(root)/name).read_bytes()).hexdigest()==d['binding'][key]
PY
        done
        if [[ ${SPATEX_YIELD_COMMON_ENDPOINT:-0} == 1 && "$stage" == one && "$stop" == 128 && ! -s audit/followup-20261205/fixed-first-common.json ]]; then
            python3 - "$out/matched-supervision" <<'PYEND'
import json,sys
from pathlib import Path
base=Path(sys.argv[1])
paths={a:base/a/'one/eval-128.json' for a in ('single','paired','corrected')}
assert all(json.loads(p.read_bytes())['step']==128 for p in paths.values())
receipt=Path('audit/followup-20261205/fixed-first-common.json')
temp=receipt.with_suffix('.pending')
temp.write_text(json.dumps({a:str(p.resolve()) for a,p in paths.items()},indent=2)+'\n')
temp.replace(receipt)
PYEND
            exit 0
        fi
        if [[ "$stage" == natural ]]; then
            if python3 -IB "$root/select_holdout.py" "$out/matched-supervision" "$stop"; then
                if [[ ${SPATEX_REUSE_MATCHED_ROUTING:-0} == 1 ]]; then release_control; fi
                for arm in single paired corrected; do
                    taskset -c 4,5 "$py" -IB "$root/matched.py" "$arm" natural "$stop" --holdout
                done
                break 2
            else
                rc=$?
                [[ $rc == 3 ]] || exit "$rc"
            fi
        fi
        if python3 - "$out/matched-supervision/single/$stage/eval-$stop.json" <<'PY'
import json,sys
sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)
PY
        then pass=true; break; fi
    done
    if [[ "$pass" == false ]]; then break; fi
done
python3 - "$root" "$out/matched-supervision" <<'PY'
import hashlib,json,sys
from pathlib import Path
root,folder=map(Path,sys.argv[1:])
sys.path.insert(0,str(root/'continuation'))
from native_gate import recount
rows={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*/*/eval-*.json')}
budgets={str(p.relative_to(folder)):json.loads(p.read_bytes()) for p in folder.glob('*/*/budget.json')}
assert rows or budgets
qualified=None
selection=folder/'holdout-selection.json'
if selection.exists():
    selected=json.loads(selection.read_bytes())
    path=folder/'single/natural'/f"eval-{selected['step']}.json"
    candidate=json.loads(path.read_bytes())
    trial=json.loads((path.parent/'independent-holdout.json').read_bytes())
    assert trial['identity']['selection_sha']==hashlib.sha256(selection.read_bytes()).hexdigest()
    original=recount(candidate['rows'])
    fresh=recount(trial['rows'])
    weights=path.parent/'checkpoint.pt'
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==candidate['checkpoint_sha']==trial['identity']['checkpoint_sha']
    if min(original['joint'],original['quiet'],fresh['joint'],fresh['quiet'])>=12:
        qualified=dict(evaluation=str(path),checkpoint=str(weights),sha256=candidate['checkpoint_sha'],original=original,fresh=fresh)
temp=root/'matched-result.pending'
temp.write_text(json.dumps(dict(evaluations=rows,budget_limited=budgets,qualifying_diagnostic=qualified,official_updates=0),indent=2)+'\n')
temp.replace(root/'matched-result.json')
PY
# A qualifying diagnostic admits the native trainer comparison. Its independent panels decide Gate 4.
if python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["qualifying_diagnostic"] is None)' "$root/matched-result.json"; then
    if [[ ${BASELINE_WORKER_UNIT:-} == baseline-dec05-g7 ]]; then
        flock -u 7
        flock -u 8
        exec bash "$root/continuation/cuda-native.sh"
    fi
    unit=baseline-fixed-native-gate3-1204
    if ! systemctl --user is-active --quiet "$unit"; then
        bash audit/completion-20261203/resources/bound.sh fixed-native-gate3 7 11 9.8 --gpu -- bash "$root/continuation/cuda-native.sh"
    fi
fi
