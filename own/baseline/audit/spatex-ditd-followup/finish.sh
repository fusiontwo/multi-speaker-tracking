#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
while true; do
    python3 -IB progress.py > /dev/null
    if [[ -f retained.csv ]]; then python3 -IB summarize.py --live; fi
    if [[ $(python3 -c 'import json; print(json.load(open("progress.json"))["complete"])') == 1500 && -f retained.csv ]]; then break; fi
    sleep 60
done
python3 -IB summarize.py
python3 -IB summarize.py --verify
sha256sum PLAN.md score.py run.sh reuse.py retained.csv provenance.py provenance.json control.py control.json \
    summarize.py progress.py finish.sh launch.sh rows/*.jsonl scenes.csv summary.json RESULTS.md > SHA256SUMS.tmp
sha256sum --quiet -c SHA256SUMS.tmp
mv -f SHA256SUMS.tmp SHA256SUMS
