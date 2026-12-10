#!/usr/bin/env bash
# Track B (research baseline): fill the common diarization benchmark with the official pipelines.
# Each job writes plain per-recording RTTMs; research_baseline/score_diarization.py scores them.
set -euo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
root=$(realpath .artifacts)
out="$root/outputs"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$root/hub" PYANNOTE_METRICS_ENABLED=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/miniconda3/bin:/usr/local/bin:/usr/bin:/bin"
job=${1:?job name required}
resume() { if [[ -f $1/command.json ]]; then echo --resume; fi; }
case "$job" in
    community-nsf)
        folder="$out/research-community-nsf"
        "$root/env/community/bin/python" recipes/ami.py community nsf "$folder" --inference-only $(resume "$folder")
        ;;
    diarizen-v2-ihm)
        folder="$out/research-diarizen-v2-ihm"
        "$root/env/diarizen-gpu/bin/python" recipes/ami.py diarizen-v2 ihm "$folder" --diarizen-batch 4 --inference-only $(resume "$folder")
        ;;
    community-vox-b)
        python tools/run_community_benchmark.py voxconverse --independent --device cuda --gpu-lock "$root/night-side-gpu.lock"
        ;;
    *)
        echo "Unknown job $job" >&2
        exit 64
        ;;
esac
