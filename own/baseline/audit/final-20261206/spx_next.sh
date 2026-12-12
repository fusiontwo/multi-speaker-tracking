#!/bin/bash
set -euo pipefail
d=audit/final-20261206
root=audit/completion-20261203/spatex/single
base=.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision
export TORIO_USE_FFMPEG_VERSION=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PRA_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
py=(taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB "$d/spx_timing.py")
if [[ -s "$d/spx-first-levels.json" ]] && python3 -c 'import sys,json; d=json.load(open(sys.argv[1])); sys.exit(not ("validation" in d and not d["passed"]))' "$base/single/levels/eval-128.json"; then
  bash "$d/diverse.sh"
fi
for stage in four levels natural; do
  passed=0
  for stop in 128 384 768 1280 1896; do
    for arm in single paired corrected; do
      [[ -s "$base/$arm/$stage/eval-$stop.json" ]] || "${py[@]}" "$arm" "$stage" "$stop"
    done
    if [[ "$stage" == levels && "$stop" == 128 && ! -s "$d/spx-first-levels.json" ]]; then
      # Yield only at a matched comparison point. The same checkpoints and
      # registered pass decision are consumed on the next GPU admission.
      date +%s > "$d/spx-first-levels.json"
      exit 0
    fi
    if [[ "$stage" == natural ]]; then
      if python3 -IB "$root/select_holdout.py" "$base" "$stop"; then
        for arm in single paired corrected; do
          [[ -s "$base/$arm/natural/independent-holdout.json" ]] || "${py[@]}" "$arm" natural "$stop" --holdout
        done
        passed=1
        break
      else
        rc=$?
        [[ $rc == 3 ]] || exit "$rc"
      fi
    elif python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$base/single/$stage/eval-$stop.json"; then
      passed=1
      break
    fi
  done
  if (( passed == 0 )); then
    echo "{\"status\":\"registered interval exhausted\",\"stage\":\"$stage\"}" > "$d/spx-done.json"
    exit 0
  fi
done
python3 - "$base" "$d" <<'PY'
import json,sys
from pathlib import Path
b,d=map(Path,sys.argv[1:]);s=json.loads((b/'holdout-selection.json').read_bytes())
read=lambda p:json.loads(p.read_bytes())
steps=s['step']
r=[read(b/'single/natural'/name)['rows'] for name in (f'eval-{steps}.json','independent-holdout.json')]
v=[[sum(x['joint'] for x in rows),sum(bool(x['quiet_correct']) for x in rows)] for rows in r]
(d/'spx-done.json').write_text(json.dumps(dict(common_step=steps,joint_quiet=v,eligible_for_native=min(map(min,v))>=12)))
PY
