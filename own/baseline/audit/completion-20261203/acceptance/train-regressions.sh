#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/acceptance
p=.artifacts/env/spatex-train-gpu/bin/python
for check in fixed4_resume paired_activity single_target_geometry; do
    "$p" -IB "tests/test_spatex_${check}.py" > "$r/overnight-$check.log" 2>&1
done
python3 -IB tests/test_phasecoder_patch_geometry.py > "$r/overnight-phase-geometry.log" 2>&1
