#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python score.py | tee logs/score.log
.venv/bin/python mechanisms.py
.venv/bin/python proxy_diagnostics.py
.venv/bin/python oracle_metrics.py | tee logs/oracle_metrics.log
comparison=../llm-only/comparison-30b
if [[ ! -d "$comparison/results/original-4b/figures" ]]; then
    .venv/bin/python plot.py --study 4b --destination "$comparison/results/original-4b/figures"
fi
if [[ -f "$comparison/results/30b/receipt.json" && -f "$comparison/results/4b-control/receipt.json" ]]; then
    .venv/bin/python "$comparison/evaluate.py"
    .venv/bin/python "$comparison/verify_scores.py"
fi
if [[ -f ../llm-only/frontier/results/receipt.json ]]; then
    .venv/bin/python ../llm-only/frontier/evaluate.py
    .venv/bin/python ../llm-only/frontier/publish.py
fi
.venv/bin/python artifact_audit.py | tee logs/artifact-audit.log
