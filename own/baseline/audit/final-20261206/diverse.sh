#!/bin/bash
set -euo pipefail
d=audit/final-20261206
base=.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision
py=(taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB)
for n in 64 128; do
  stop=$((128+n))
  for arm in single paired corrected; do
    if ! python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["stage_step"]<int(sys.argv[2]))' "$base/$arm/levels/progress.json" "$stop"; then
      "${py[@]}" "$d/spx_timing.py" "$arm" levels 384 --save-until "$stop"
    fi
    if [[ "$n" == 128 && ! -s "$d/diverse/$arm/fixed-dev-dev.json" ]]; then
      "${py[@]}" "$d/diverse_spx.py" "$arm" fixed-dev "$n"
    fi
    if [[ ! -s "$d/diverse/$arm/progress.json" ]] || ! python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["updates"]<int(sys.argv[2]))' "$d/diverse/$arm/progress.json" "$n" || [[ "$n" == 128 && ! -s "$d/diverse/$arm/new-speech-dev.json" ]]; then
      "${py[@]}" "$d/diverse_spx.py" "$arm" new-speech "$n"
    fi
  done
done
