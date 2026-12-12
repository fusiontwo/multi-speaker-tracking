#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/diarizen
native=$base/audit/diarizen-v2-followup
while [[ ! -s "$src/continued.json" ]]; do
    [[ $(systemctl --user show diarizen-v2-aishell4-full-cpu -p FreezerState --value) == frozen ]] || exit 0
    sleep 30
done
[[ $(systemctl --user show diarizen-v2-aishell4-full-cpu -p FreezerState --value) == frozen ]] || exit 0
if [[ -s "$src/remaining.path" ]]; then stage=$(cat "$src/remaining.path"); else
    stage=$(mktemp -d /dev/shm/diarizen-v2-remaining-XXXXXXXX)
    echo "$stage" > "$src/remaining.path"
fi
previous=$(cat "$src/continue.path")
[[ $(stat -c %a "$stage") == 700 && $(stat -f -c %T "$stage") == tmpfs ]]
while (( $(stat -f -c '%a*%S' "$stage") < 3200000000 )); do sleep 30; done
/usr/bin/python3 -IB "$src/remaining.py" setup "$stage"
if ! systemctl --user --quiet is-active diarizen-aishell4-remaining-watch-1203; then
    systemd-run --user --collect --unit=diarizen-aishell4-remaining-watch-1203 -p "WorkingDirectory=$base" -p MemoryMax=256M -p MemorySwapMax=0 -p Nice=17 /usr/bin/python3 -IB "$src/remaining.py" monitor "$stage"
fi
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled PYANNOTE_METRICS_ENABLED=0 TMPDIR="$native/full-meeting/tmp" XDG_CACHE_HOME="$native/full-meeting/cache" MPLCONFIGDIR="$native/full-meeting/cache/mpl"
exec taskset -c 0-3 bwrap --die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp \
    --ro-bind "$native/full-meeting" /tmp/diar-original --ro-bind "$previous" /tmp/diar-continuation \
    --bind "$stage/view" "$native/full-meeting" --chdir "$native" /usr/bin/python3 -IBu "$native/full_meeting.py" run
