#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
root=$(realpath .artifacts)
out="$root/outputs"
data_python="$root/env/data/bin/python"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$root/hub" PYANNOTE_METRICS_ENABLED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
job=${1:?benchmark instance name required}
role=${job##*-}
repeat=()
if [[ $role == independent ]]; then repeat=(--independent); fi

case "$job" in
    community-ali-primary|community-ali-independent)
        cores=2,3
        if [[ $role == independent ]]; then cores=6,7; fi
        taskset -c "$cores" python -u tools/run_community_benchmark.py alimeeting --device cpu --concurrent-primary "${repeat[@]}"
        python tools/results.py --model community
        ;;
    vox-community|vox-diarizen)
        (
            flock -x 9
            "$data_python" tools/prepare_voxconverse.py --references-only
            originals="$HOME/baseline-backup-20261125-zHoBz4/relocated-original/data_external/beyond_voxconverse/test"
            if [[ -d $originals ]]; then
                "$data_python" tools/restore_voxconverse_wavs.py --source-wavs "$originals"
            else
                "$data_python" tools/verify_voxconverse_archive.py --restore-inputs
                "$data_python" tools/restore_voxconverse_wavs.py
            fi
        ) 9>"$root/vox-inputs.lock"
        if [[ $job == vox-community ]]; then
            taskset -c 4,5 python tools/run_community_benchmark.py voxconverse --independent --device cpu
            python tools/results.py --model community
        else
            CUDA_VISIBLE_DEVICES= taskset -c 14,15 "$root/env/diarizen-independent/bin/python" recipes/ami.py diarizen-v2 voxconverse "$out/diarizen-v2-independent-voxconverse" --resume --diarizen-batch 4
            python tools/results.py --model diarizen
        fi
        ;;
    rsl-test-audio)
        originals="$HOME/baseline-backup-20261125-zHoBz4/relocated-original/data_external/rsl2019/RSL2019/test_data"
        "$data_python" tools/restore_rsl_test_audio.py "$originals"
        ;;
    rsl-primary|rsl-independent)
        folder="$out/phase-rsl-dev-fractional"
        decoder="$root/env/phasecoder/bin/python"
        cores=12
        extra=(--restore-test-inputs)
        if [[ $role == independent ]]; then
            folder="$folder-independent"
            decoder="$root/env/phasecoder-independent/bin/python"
            cores=13
            extra=()
        fi
        if [[ ! -s $folder/recordings.json ]]; then
            RSL2019_RANGE_CACHE=1 JAX_PLATFORMS=cpu taskset -c "$cores" "$decoder" -u recipes/phasecoder_release_layout.py rsl_dev "$folder" --fractional-pcm "${extra[@]}"
        fi
        "$decoder" recipes/phasecoder_rsl_dev_summary.py "$folder" --appendix-grid
        ;;
    array-inputs)
        for speakers in 2 3; do
            python tools/cache_arraydps_test_inputs.py restore --speakers "$speakers"
        done
        python recipes/arraydps_octave_env.py
        for speakers in 2 3; do
            python -u tools/cache_arraydps_test_inputs.py save --speakers "$speakers" --follow &
            writer=$!
            "$root/env/arraydps-gpu/bin/python" -u tools/prepare_arraydps_spatial_split.py --speakers "$speakers"
            wait "$writer"
        done
        ;;
    array-primary|array-independent|array-score-primary|array-score-independent)
        decoder="$root/env/arraydps-gpu/bin/python"
        scores="$out/arraydps-table2-scores"
        if [[ $role == independent ]]; then
            decoder="$root/env/arraydps-independent/bin/python"
            scores="$out/arraydps-table2-independent-scores"
        fi
        folder="$out/arraydps-table2-$role"
        if [[ $job == array-score-* ]]; then
            "$decoder" -u recipes/arraydps_spatial_score.py --speakers 2 --trials "$folder" --output "$scores" --wait
        else
            "$decoder" -u recipes/arraydps_spatial_benchmark.py --table 2 --python "$decoder" --output "$folder" --verify-restored-inputs "${repeat[@]}"
        fi
        ;;
    dixtral-primary|dixtral-independent)
        python tools/cache_official_audio.py nsf-audio --flac
        decoder="$root/env/dixtral-gpu/bin/python"
        if [[ $role == independent ]]; then decoder="$root/env/dixtral-independent/bin/python"; fi
        "$decoder" -u tools/dixtral_qa_native.py "$role"
        ;;
    diarizen-nsf-independent)
        python tools/cache_official_audio.py nsf-audio --flac
        CUDA_VISIBLE_DEVICES= taskset -c 8,9 "$root/env/diarizen-independent/bin/python" recipes/ami.py diarizen-v2 nsf "$out/diarizen-v2-independent-nsf" --resume --diarizen-batch 4
        python tools/results.py --model diarizen
        ;;
    nemo-primary|nemo-independent)
        python tools/cache_official_audio.py nsf-audio --flac
        python -u tools/run_nemo_latencies.py ali-near sdm ihm nsf-sc "${repeat[@]}"
        python tools/results.py --model nemotron
        ;;
    dicow-ami-primary|dicow-ami-independent)
        export DICOW_COMPACT_CTC=1
        if [[ $role == primary ]]; then
            python -u tools/run_dicow_primary.py oracle --datasets ami-ihm --wait-inputs
        else
            "$root/env/dicow-independent/bin/python" -u recipes/dicow_batches.py "$root/data/manifests/ami/ami-ihm-mix_cutset_test.jsonl.gz" "$out/dicow-independent-ami-ihm-oracle-native" --expected 16 --group-size 1
            python tools/results.py --model dicow
        fi
        ;;
    dicow-mixtures-primary)
        DICOW_COMPACT_CTC=1 python -u tools/run_dicow_primary.py oracle --datasets lsmix-1 lsmix-2 lsmix-3 libri2-clean libri3-clean --cache-cut-features --wait-inputs
        ;;
    spatex-fixed|spatex-matched)
        if [[ $job == spatex-fixed ]]; then
            nice -n 5 taskset -c 11 python tools/spatex_figure2.py cpu
        else
            nice -n 5 taskset -c 10 python tools/spatex_figure2.py matched-independent
        fi
        ;;
    moss-aishell-primary)
        "$root/env/moss/bin/python" -u recipes/moss_aishell.py "$out/moss-aishell-2" --resume
        "$root/env/moss/bin/python" recipes/moss_release_eval.py aishell "$out/moss-aishell-2" --score --channel-mean
        ;;
    moss-ali-primary|moss-ali-independent)
        decoder="$root/env/moss/bin/python"
        folder="$out/moss-ali-mean"
        if [[ $role == independent ]]; then
            decoder="$root/env/moss-independent/bin/python"
            folder="$out/moss-alimeeting-independent"
        fi
        for index in {0..19}; do
            flock "$root/large-gpu.lock" python recipes/scheduled_gpu.py "$decoder" -u recipes/moss_release_eval.py alimeeting "$folder" --start "$index" --count 1
        done
        "$decoder" recipes/moss_release_eval.py alimeeting "$folder" --score
        python tools/results.py --model moss
        ;;
    moss-podcast-inputs)
        python tools/fetch_dataset.py locks/moss-google.json "$root/data/moss-google" --only validation/metadata.jsonl
        python tools/fetch_dataset.py locks/moss-google.json "$root/data/moss-google" --workers 3
        ;;
    moss-independent)
        python -u tools/repeat_moss.py --wait-for-podcast-audio
        ;;
    *)
        echo "Unknown speech evaluation instance: $job" >&2
        exit 64
        ;;
esac
