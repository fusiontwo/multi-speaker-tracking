#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=audit/completion-20261203
r=audit/run-20261205
d=audit/followup-20261205
: "${BASELINE_CUTOFF:=2026-12-06T00:52:26+09:00}"
export BASELINE_CUTOFF
case "$1" in
  tail) set -- tail 9 12 10 36 24 1200 gpu env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 bash -ec '.artifacts/env/dicow-independent/bin/python -IB "$1/tail/check.py" && python3 -IB "$2/finalize_tail.py"' tail "$p/dicow" "$d";;
  gemma) set -- g4 19 25 22 36 28 14400 gpu bash "$d/gemma.sh";;
  fixed) set -- g7 7 11 9.8 36 24 36000 gpu env SPATEX_REUSE_MATCHED_ROUTING=1 SPATEX_YIELD_COMMON_ENDPOINT=1 bash "$p/spatex/single/matched.sh";;
  phase)
    if [[ "$BASELINE_CUTOFF" == '2026-12-06T00:52:26+09:00' && -s "$d/phase-curriculum/complete.json" ]]; then
      admission=$(date -d "$BASELINE_CUTOFF" +%s)
      now=$(date +%s)
      (( now < admission - 20 )) || exit 75
      if (( now > admission - 1800 )); then
        export BASELINE_STAGE_ADMISSION_END=$admission BASELINE_STAGE_SAVE_BY=$((admission+550))
        export BASELINE_CUTOFF=2026-12-06T01:02:00+09:00
        export BASELINE_SECONDS=$(( ${BASELINE_SECONDS:-1800}+565 ))
      fi
    fi
    set -- g6 4 6 5.7 36 24 21600 gpu env "BASELINE_STAGE_ADMISSION_END=${BASELINE_STAGE_ADMISSION_END:-inf}" "BASELINE_STAGE_SAVE_BY=${BASELINE_STAGE_SAVE_BY:-inf}" bash "$d/phase.sh";;
  precision) set -- precision 4 8 7 36 24 2400 gpu flock -n .artifacts/large-gpu.lock flock -n .artifacts/dicow-second-gpu.lock env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .artifacts/env/spatex-gpu/bin/python -IB "$d/batch_eight.py";;
  nemotron) exec bash "$r/resume.sh" g5;;
  dixtral) set -- dixtral 10 16 14 36 24 1200 gpu env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral/bin/python -IB "$p/dixtral/replay.py" run;;
  c2) set -- c2 4 6 5.4 40 36 28800 cpu taskset -c 8,9 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "PYTHONPATH=$PWD/.artifacts/src/community-benchmark-20250814/src" .artifacts/env/community/bin/python -BP "$d/community_resume.py";;
  c2score) set -- c2score 1 2 1.6 36 36 1800 cpu taskset -c 8 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash -ec '.artifacts/env/community-first-score-metrics/bin/python -IB "$1/community/august_score.py" && python3 -IB "$2/community_gap.py"' score "$p" "$d";;
  c1) exec bash "$r/resume.sh" "$1";;
  *) exit 2;;
esac
exec python3 -IB "$r/start_worker.py" "$@"
