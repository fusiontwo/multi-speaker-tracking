#!/usr/bin/env bash
# Resume the interrupted independent (environment B) diarization repeats on the GPU.
# The CPU-only repeats needed about 15 CPU-minutes per recording. Earlier repeats of this
# project already mix CPU and CUDA recordings inside one environment-B run, and each
# recording keeps its own device in recordings.json.
set -euo pipefail
# Keep one immutable script image: this file may be edited while a long job runs.
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
root=$(realpath .artifacts)
out="$root/outputs"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$root/hub" PYANNOTE_METRICS_ENABLED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/miniconda3/bin:/usr/local/bin:/usr/bin:/bin"
job=${1:?job name required}
case "$job" in
    diarizen-nsf)
        "$root/env/diarizen-independent/bin/python" recipes/ami.py diarizen-v2 nsf "$out/diarizen-v2-independent-nsf" --resume --diarizen-batch 4
        ;;
    diarizen-vox)
        "$root/env/diarizen-independent/bin/python" recipes/ami.py diarizen-v2 voxconverse "$out/diarizen-v2-independent-voxconverse" --resume --diarizen-batch 4
        ;;
    aishell-r-base-a|aishell-r-base-b|aishell-r-v2-a|aishell-r-v2-b)
        # PROTOCOL.md "DiariZen AISHELL-4 repeatable SoX dither": one pre-registered fixed-seed conversion.
        model=diarizen; prefix=diarizen
        if [[ $job == aishell-r-v2-* ]]; then model=diarizen-v2; prefix=diarizen-v2; fi
        env_name=diarizen-gpu; folder="$out/$prefix-aishell4-soxr"
        if [[ $job == *-b ]]; then env_name=diarizen-independent; folder="$out/$prefix-independent-aishell4-soxr"; fi
        if [[ $job == *-b ]]; then
            # Environment B only after environment A is inside the registered tolerance (published 9.8 / 10.1).
            target=9.8; if [[ $model == diarizen-v2 ]]; then target=10.1; fi
            first_score=$(awk '/^\*\*\* OVERALL \*\*\*/{print $4}' "$out/$prefix-aishell4-soxr/dscore.txt" 2>/dev/null || true)
            if [[ -z $first_score ]] || ! python3 -c "import sys; sys.exit(abs(float('$first_score')-$target)>0.10)"; then
                echo "environment A is ${first_score:-missing} against $target: independent run not started"
                exit 0
            fi
        fi
        share=()
        first="$out/diarizen-aishell4-soxr"
        if [[ $folder != "$first" ]]; then share=(--share-identical-mono "$first"); fi
        resume=()
        if [[ -f $folder/command.json ]]; then resume=(--resume); fi
        "$root/env/$env_name/bin/python" recipes/ami.py "$model" aishell4 "$folder" --diarizen-batch 4 --sox-repeatable "${share[@]}" "${resume[@]}"
        ;;
    community-vox)
        python tools/run_community_benchmark.py voxconverse --independent --device cuda --gpu-lock "$root/night-side-gpu.lock"
        ;;
    *)
        echo "Unknown job $job" >&2
        exit 64
        ;;
esac
