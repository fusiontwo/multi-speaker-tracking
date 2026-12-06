#!/bin/bash
set -euo pipefail
r=audit/completion-20261203
while [[ ! -s "$r/spatex/scores.json" ]]; do sleep 25; done
while [[ ! -s "$r/gemma/g3-training.json" ]] && systemctl --user --quiet is-active phasecoder-real-g3-bound-1203; do sleep 25; done
exec bash "$r/spatex/dispatch.sh" all
