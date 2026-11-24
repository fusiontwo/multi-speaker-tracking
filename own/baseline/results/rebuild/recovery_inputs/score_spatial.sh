#!/usr/bin/env bash
set -euo pipefail
while systemctl --user is-active --quiet run-u226.service; do sleep 30; done
test "$(find results/rebuild/spatial_paper_libricss -name receipt.json | wc -l)" -eq 60
scripts/run_rebuild_guarded.sh "$PWD/.venv/bin/python" -m evaluation.rebuild.libricss_paper_score results/manifests/sessions.jsonl results/rebuild/spatial_paper_libricss docs/rebuild/spatial_paper_libricss.json --complete --repeats results/rebuild/spatial_paper_repeats
