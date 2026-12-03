#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
exec 8>"$d/job.lock"
flock -n 8
test "$PWD" = "$(cd "$d/../../.." && pwd)"
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 20 ]; do sleep 30; done
python3 -B tools/training_disk_preflight.py "$d" --data 350000000 --checkpoints 0 --temporary 100000000 --reserve 8000000000 --capture-seconds 3600 > "$d/disk.json"
python3 -B "$d/resources.py" > "$d/preflight.json"
.artifacts/env/spatex-train-gpu/bin/python -IBu "$d/experiment.py"
attempt=$(ls -dt "$d"/attempt-* | head -1)
.artifacts/env/spatex-train-gpu/bin/python -IBu "$d/verify.py" "$attempt"
