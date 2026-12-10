#!/usr/bin/env bash
# Keep the two DiCoW decode workers of recipes/baseline_completion_queue.sh (block 4) running until both report
# "nothing left".  A worker that stops for any other reason is started again with the identical command after 2 minutes, at
# most 5 times; completed groups and speaker batches are kept on disk, so a restart resumes where it stopped and no
# finished sample is decoded again.  Every event goes to .artifacts/logs/dicow-watchdog.log.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-dicow-watchdog bash recipes/dicow_watchdog.sh
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
cd "$base"
log="$r/logs/dicow-watchdog.log"
PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
items="lsmix-3:oracle libri2-clean:oracle libri2-clean:diar libri2-both:oracle libri2-both:diar lsmix-3:diar libri3-clean:oracle libri3-clean:diar libri3-both:oracle libri3-both:diar nsf:oracle nsf:diar"
declare -A restarts=([1]=0 [2]=0) offset=()
for w in 1 2; do offset[$w]=$(stat -c %s "$r/logs/night-dicow-w$w.log" 2>/dev/null || echo 0); done  # only lines written from now on count
say() { echo "$(date '+%F %T') $*" >> "$log"; }
say "watchdog started"
while true; do
    finished=0
    for w in 1 2; do
        if tail -c +$((offset[$w]+1)) "$r/logs/night-dicow-w$w.log" 2>/dev/null | grep -q "nothing left" && ! systemctl --user is-active --quiet "night-dicow-w$w.service"; then
            finished=$((finished+1))
            continue
        fi
        systemctl --user is-active --quiet "night-dicow-w$w.service" && continue
        if (( restarts[$w] >= 5 )); then
            say "worker $w stopped again; restart limit reached, left stopped"
            continue
        fi
        sleep 120
        systemctl --user is-active --quiet "night-dicow-w$w.service" && continue
        restarts[$w]=$((restarts[$w]+1))
        lock=$([[ $w == 1 ]] && echo "$r/large-gpu.lock" || echo "$r/dicow-second-gpu.lock")
        say "worker $w not running (last status $(systemctl --user show night-dicow-w$w.service -p ExecMainStatus --value 2>/dev/null)); restart ${restarts[$w]}"
        systemctl --user reset-failed "night-dicow-w$w.service" 2>/dev/null
        systemd-run --user --collect --working-directory="$base" --unit="night-dicow-w$w" --setenv=PATH="$PATH" \
            --setenv=HF_HUB_OFFLINE=1 --setenv=HF_HUB_CACHE="$r/hub" --setenv=PYANNOTE_METRICS_ENABLED=0 --setenv=OMP_NUM_THREADS=1 \
            --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=DICOW_CUDA_MEMORY_FRACTION=0.4 --setenv=DICOW_GROUP_SIZE=256 \
            --setenv=DICOW_SESSION_GROUP_SIZE=16 --setenv=DICOW_GPU_LOCK="$lock" \
            /bin/bash -c "python -u tools/night_dicow_worker.py $items >> $r/logs/night-dicow-w$w.log 2>&1" >> "$log" 2>&1
    done
    if (( finished == 2 )); then
        say "both workers report nothing left"
        break
    fi
    sleep 60
done
