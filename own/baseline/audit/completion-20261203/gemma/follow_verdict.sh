#!/bin/bash
set -euo pipefail
while systemctl --user --quiet is-active phasecoder-real-g3-counters-1203; do sleep 30; done
exec env OPENBLAS_NUM_THREADS=1 .artifacts/env/data/bin/python -IB audit/completion-20261203/gemma/paired_verdict.py
