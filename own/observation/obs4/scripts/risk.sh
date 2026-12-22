#!/usr/bin/env bash
# OBS4 V12–14, from obs4 root. Defaults to checksum verification.
set -euo pipefail
cd "$(dirname "$0")/.."
export THREADS=2 NEMO_GPU=''
source env.sh
check(){ sha256sum --check --quiet v1{2,3,4}/configs/{plan,frozen}.sha256 v12/configs/eval.sha256; }
case "${1:-verify}" in
 inputs)
    python v12/holdout/freeze.py
    python v12/forced/build.py
    python v12/forced/versions.py
    python v12/forced/check.py
    python v12/css/prepare.py
    python v12/css/alignment.py
    python v12/css/extra.py
    python v12/uma/decode.py
    python v12/uma/reference.py
    python v12/uma/validate.py
    python v14/ov30/prepare.py
    ;;
 train)
    python v12/dataset.py
    python v12/fit.py full13 full42 full73 acoustic13 no_history13 no_phase13 no_reference13 no_projection13 no_pair13
    python v13/contrast.py
    python v14/train.py
    ;;
 acquire)
    for job in holdout css uma;do python v12/spatial.py "$job" pc;done
    python v14/extract.py pc
    bash v12/device.sh holdout css uma ov30
    python v12/build.py holdout css uma
    python v14/extract.py features
    ;;
 predict)
    check
    for v in v12 v13 v14;do python "$v/infer.py" holdout css uma;done
    python v14/infer.py ov30
    python v14/controls.py
    python v12/diagnostic.py infer n01 fresh
    python v14/past.py infer n01 fresh
    ;;
 score)
    check
    python v12/score.py primary segments css uma uma_lex uma_uncut
    python v14/score.py primary css uma ov30
    python v12/diagnostic.py score n01 fresh
    python v14/past.py score n01 fresh
    python v12/limits.py primary segments css uma n01 fresh
    python v12/tables.py
    python v14/frontier.py
    python v14/precision.py
    ;;
 blind)
    python v12/audit/parity.py
    python v13/parity.py
    python v14/parity.py
    ;;
 recheck)
    for job in recount compare opportunity;do python "v12/recheck/$job.py";done
    bash v14/recheck/run.sh
    ;;
 cpu)
    taskset -c 4,5 models/nemo.sh v12/live.py cpu v12 v13 v13_q8
    taskset -c 0,1,2,3 models/nemo.sh v14/live.py cpu v14 v14_q8
    models/nemo.sh v14/repeat.py cpu v14 v14_q8
    CLOCK_THREADS=6 CLOCK_PREFIX=six_ taskset -c 0,1,2,3,4,5 models/nemo.sh v14/repeat.py cpu v14 v14_q8
    models/nemo.sh v14/sustain.py
    ;;
 gpu) bash v12/device.sh clock12 clock14;;
 verify)
    check
    sha256sum --check --quiet v12/recheck/SHA256SUMS v14/recheck/SHA256SUMS
    sha256sum --check --quiet results/figure_data/obs4_risk/SHA256SUMS
    echo 'OBS4 V12–14 checksums OK';;
 *) echo "$0 inputs|train|acquire|predict|score|blind|recheck|cpu|gpu|verify";exit 2;;
esac
