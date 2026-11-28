#!/usr/bin/env bash
# Stop the main remediation queue at the start of its SPATEX GPU steps and continue with recipes/remediation_gpu_queue_rest.sh.
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
log=$r/logs/remediation-gpu-queue.log
until grep -q 'start: spatex table default-batch' "$log" || ! systemctl --user is-active --quiet strict-remediation-gpu.service; do sleep 2; done
systemctl --user stop strict-remediation-gpu.service
echo "== $(date '+%F %T') handover: main queue stopped at its SPATEX steps (blocked on author assets; user 2026-11-28); continuing with recipes/remediation_gpu_queue_rest.sh" >> "$log"
systemd-run --user --collect --working-directory="$base" --unit=strict-remediation-rest \
    bash -c "bash recipes/remediation_gpu_queue_rest.sh >> $r/logs/remediation-gpu-rest.log 2>&1"
