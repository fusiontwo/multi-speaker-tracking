#!/usr/bin/env bash
# SPATEX fixed-4 Gate 3 continuation (PROTOCOL.md amendment appended 19:59 KST): up to 3 holds of the tiny-set training continuing
# from one saved state, switch test after each hold, early-stop / pass rules as registered; Gate 4 (run/1.pt, --mode val) in one
# more hold only if Gate 3 passes. Each GPU step: EXCLUSIVE double flock, <= 30 min, after nvidia-smi; stop if free disk < 8 GB.
#   setsid nohup bash recipes/spatex_fixed4_gate3cont_20261202.sh >> .artifacts/outputs/spatex-fixed4-retrain-20261202/gates/gate3cont.log 2>&1 < /dev/null &
set -uo pipefail
R=/home/yereum/speech-official-XyMSS1
G=$R/outputs/spatex-fixed4-retrain-20261202/gates
T=/home/yereum/proj/multi-speaker/own/baseline/tools/spatex_fixed4_compat
py=$R/env/spatex-train-gpu/bin/python
export PYTHONDONTWRITEBYTECODE=1 TORIO_USE_FFMPEG_VERSION=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
say() { echo "== $(date '+%F %T') $*"; }
disk_ok() { [ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 8 ]; }
hold() {  # $1 = label, rest = gates.py args
    local label=$1; shift
    disk_ok || { say "free disk < 8 GB: stop before $label"; return 2; }
    say "$label: waiting for EXCLUSIVE"
    (cd "$R/src/spatex" && flock "$R/large-gpu.lock" flock "$R/dicow-second-gpu.lock" bash -c '
        echo "== $(date "+%F %T") EXCLUSIVE acquired ('"$label"'); apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr "\n" " ")"
        if [[ -n ${SPATEX_GPU_STOP_AT:-} ]] && (( $(date +%s) + 1780 > SPATEX_GPU_STOP_AT )); then
            echo "Insufficient time for this hold before the recording window"; exit 3
        fi
        python3 -B "$1/../training_disk_preflight.py" "$2" --data 0 --checkpoints 56000000 --temporary 60000000 --reserve 8000000000 --capture-seconds 1780 || exit 2
        timeout 1780 taskset -c 12-15 nice -n 10 "$0" -I -B "$1"/gates.py "${@:3}" 2>&1 | grep --line-buffered -E "^\{|Error|Traceback"
        rc=${PIPESTATUS[0]}; echo "== $(date "+%F %T") '"$label"' exit $rc; releasing EXCLUSIVE"; exit $rc' "$py" "$T" "$G" "$@")
}
decide() {  # prints PASS / STOP / CONTINUE for hold $1
    "$py" -I -B - "$G/gate3_hold$1.json" "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); h = int(sys.argv[2])
c = d['curve'][-1]; n, sw = c['eval'], c['switch']
k = round(sw['frac_closer_to_int1_than_target'] * d['n_scenes'])
E = (sw['si_snr_int1'] - n['si_snr_int1']) + (n['si_snr_target'] - sw['si_snr_target'])
L = d['train_loss_per_pass']
print('hold %d: passes %d steps %d switch %d/16 E %.2f dB SI-SNRi %.2f leakage %.2f loss %.4f' % (
    h, d['passes'], d['optimizer_steps'], k, E, n['si_snri'], n['si_snr_int_sum'], L[-1]), file=sys.stderr)
k_norm = round((1 - n['frac_closer_to_int1_than_target']) * d['n_scenes'])
print('hold %d: normal-DOA output closer to the target in %d/16' % (h, k_norm), file=sys.stderr)
if k >= 12 and k_norm >= 12:
    print('PASS')
elif h >= 2 and k <= 3 and E <= 14.13:
    print('STOP')
else:
    print('CONTINUE')
PY
}
for h in 1 2 3; do
    if [[ ! -s "$G/gate3_hold$h.json" ]]; then
        hold "gate3 hold $h" --mode tiny --device cuda:0 --n_scenes 16 --accum 2 --minutes 25 --eval_every 10 --fraction 0.711 \
        --threads 2 --state "$G/gate3_state.pt" --out "$G/gate3_hold$h.json"
        rc=$?; [ $rc -eq 0 ] && [ -s "$G/gate3_hold$h.json" ] || { say "hold $h failed (exit $rc): stop"; exit 1; }
    fi
    verdict=$(decide "$h") || exit 1; say "hold $h verdict: $verdict"
    [ "$verdict" = PASS ] && break
    [ "$verdict" = STOP ] && { say "early stop after hold $h (registered rule)"; exit 0; }
    if [[ ! -s "$G/gate3_hold$((h+1)).json" ]]; then sleep 30; fi
done
[ "${verdict:-}" = PASS ] || { say "GATE3_NOT_PASS after the 3 allowed holds"; exit 0; }
say "Gate 3 PASS (rule (v) >= 12/16): Gate 4 next"
hold "gate4" --mode val --device cuda:0 --val_scenes 200 --chunk 600 --chunks 2 --fraction 0.711 --threads 1 --out "$G/gate4.json"
rc=$?; say "Gate 4 exit $rc"; exit "$rc"
