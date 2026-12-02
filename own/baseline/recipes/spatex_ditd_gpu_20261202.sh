#!/usr/bin/env bash
# SPATEX dITD second execution (PROTOCOL.md "Registered 2026-12-02 10:28 KST: SPATEX PAPER-FAITHFUL tolerance protocol", rule (c)):
# GPU fp32 batch-1 execution of the official model, saved-testset loader and network.metrics on all 500 scenes of 1_4ch_fixed,
# 3_var_match, 9ch_unmatch, 10ch_unmatch (light per-pair record: cuFFT vs CPU lag, top-2 margins), then, if time remains,
# GPU AMP batch-1 on 1_4ch_fixed (batch-composition control). S lease only (dicow-second-gpu.lock), per-process cap
# 0.1616 x 15.47 = 2.5 GiB, hard wall-clock limit 10 min for the whole lease hold. Starts only after the Nemotron EXCLUSIVE
# block has exited (coordinator instruction).
#   setsid nohup bash recipes/spatex_ditd_gpu_20261202.sh >> .artifacts/outputs/spatex-ditd-20261202/gpu.log 2>&1 < /dev/null &
set -uo pipefail
R=/home/yereum/speech-official-XyMSS1
O=$R/outputs/spatex-ditd-20261202
T=/home/yereum/proj/multi-speaker/own/baseline/tools/spatex_ditd
py=$R/env/spatex-gpu/bin/python
export PYTHONDONTWRITEBYTECODE=1 TORIO_USE_FFMPEG_VERSION=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
say() { echo "== $(date '+%F %T') $*"; }
# (the Nemotron EXCLUSIVE block ended at 10:49; the coordinator lifted the hold; a pgrep wait here also matched other shells)
[ "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" -ge 21 ] || { say "free disk < 21 GB: stop"; exit 1; }
say "waiting for the S lease"
flock "$R/dicow-second-gpu.lock" bash -c '
    py=$1; T=$2; O=$3
    end=$(( $(date +%s) + 600 ))
    echo "== $(date "+%F %T") S lease acquired"
    for job in "fp32 1_4ch_fixed spatex_variable" "fp32 3_var_match spatex_variable" "fp32 9ch_unmatch spatex_variable_budget9" \
               "fp32 10ch_unmatch spatex_variable_budget10" "amp 1_4ch_fixed spatex_variable"; do
        set -- $job
        left=$(( end - $(date +%s) ))
        [ $left -gt 30 ] || { echo "== $(date "+%F %T") 10-min lease budget used up before $job: skipped"; continue; }
        out=$O/gpu-$1-b1-$2.jsonl
        timeout $left taskset -c 12-15 nice -n 10 "$py" -I "$T"/ditd_diag.py --mode model --light --device cuda:0 --precision $1 \
            --subset $2 --experiment $3 --fraction 0.1616 --threads 1 --out "$out.part" 2>&1 | grep -v -i -E "warn|_VF|stft" | tail -2
        rc=${PIPESTATUS[0]}
        if [ $rc -eq 0 ]; then mv "$out.part" "$out"; else echo "== $(date "+%F %T") $job exit $rc (partial file kept as .part)"; fi
    done
    echo "== $(date "+%F %T") releasing the S lease"' _ "$py" "$T" "$O"
say "done"
