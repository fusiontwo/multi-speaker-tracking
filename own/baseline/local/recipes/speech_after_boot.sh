#!/usr/bin/env bash
set -euo pipefail
# Keep one immutable script image while a benchmark runs across repository updates.
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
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

restore_nemo_headset_inputs() (
    flock -x 9
    if python tools/verify_nemo_headset_cache.py; then return; fi
    source_dir="$base/../data/notsofar/raw/benchmark-datasets/eval_set/240825.1_eval_full_with_GT"
    if [[ -d $source_dir ]]; then python tools/restore_nsf_close.py "$source_dir"; fi
    python tools/fetch_dataset.py locks/nsf-close.json "$root/data/nsf-close" --workers 3
    "$data_python" tools/prepare_nsf_mhm.py
    python tools/verify_nemo_headset_cache.py
) 9>"$root/nemo-headset-inputs.lock"

case "$job" in
    msdwild-reference-inputs)
        originals="$HOME/baseline-backup-20261125-zHoBz4/relocated-original/data_external/msdwild_few_val/wav"
        python tools/fetch_dataset.py locks/msdwild-audio.json "$root/data/msdwild" --local "$originals" --local-strip-prefix raw_wav --workers 3
        ;;
    ramc-inputs)
        archive="$HOME/baseline-backup-20261125-zHoBz4/relocated-original/data_external/magicdata_ramc/test_transport/test.tar.gz"
        options=()
        if [[ -f $archive ]]; then options+=(--archive "$archive"); fi
        "$data_python" tools/restore_ramc_test.py "${options[@]}"
        ;;
    ramc-independent)
        python recipes/repeat_matching_units.py --wait-inputs --only diarizen-independent-ramc diarizen-v2-independent-ramc
        ;;
    ramc-community)
        until python -c "import json,pathlib,sys; root=pathlib.Path('.artifacts'); rows=json.loads((root/'data/diarization-benchmarks/ramc/manifest.json').read_bytes()); sys.exit(not ((root/'outputs/ramc-restored-test/completed.json').is_file() and len(rows)==43 and all(pathlib.Path(r['file']).is_file() for r in rows)))"; do sleep 25; done
        python tools/run_community_benchmark.py ramc --independent
        ;;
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
    rsl-source-metadata)
        decoder="$root/env/phasecoder/bin/python"
        report=evidence/inputs/phase-rsl-archive-metadata.json
        # The first scan was launched as a transient service. Let its live reader finish.
        while [[ ! -s $report ]] && systemctl --user is-active --quiet official-phase-rsl-archive-metadata.service; do
            sleep 30
        done
        if [[ ! -s $report ]]; then
            RSL2019_RANGE_CACHE=1 nice -n 12 "$decoder" -u tools/verify_phase_rsl_archive_metadata.py
        fi
        nice -n 8 "$decoder" tools/verify_phase_rsl_utterance_generation.py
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
    array-verified-input-links)
        for speakers in 2 3; do
            python -u tools/cache_arraydps_test_inputs.py link --speakers "$speakers" --follow
        done
        ;;
    array-primary|array-independent|array-score-primary|array-score-independent|array-remaining-primary|array-remaining-independent|array-score-remaining-primary|array-score-remaining-independent)
        decoder="$root/env/arraydps-gpu/bin/python"
        score_suffix=""
        if [[ $role == independent ]]; then
            decoder="$root/env/arraydps-independent/bin/python"
            score_suffix="-independent"
        fi
        tables=(2)
        if [[ $job == *-remaining-* ]]; then
            until [[ -s "$out/arraydps-table2-$role/completed.json" ]]; do sleep 60; done
            tables=(4 5 7)
        fi
        for table in "${tables[@]}"; do
            folder="$out/arraydps-table$table-$role"
            if [[ $job == array-score-* ]]; then
                speakers=2
                if [[ $table == 7 ]]; then speakers=3; fi
                "$decoder" -u recipes/arraydps_spatial_score.py --speakers "$speakers" --trials "$folder" --output "$out/arraydps-table$table$score_suffix-scores" --wait
                python tools/results.py --model arraydps
            else
                "$decoder" -u recipes/arraydps_spatial_benchmark.py --table "$table" --python "$decoder" --output "$folder" --verify-restored-inputs "${repeat[@]}"
            fi
        done
        ;;
    dixtral-primary|dixtral-independent)
        python tools/cache_official_audio.py nsf-audio --flac
        decoder="$root/env/dixtral-gpu/bin/python"
        pinned="/dev/shm/dixtral-torch210-$(id -u)"
        if [[ $role == independent ]]; then
            decoder="$root/env/dixtral-independent/bin/python"
            pinned+="-independent"
        fi
        "$decoder" tools/dixtral_torch210_runtime.py build "${repeat[@]}"
        "$pinned/venv/bin/python" -u tools/dixtral_qa_native.py "$role" --pinned-runtime
        ;;
    diarizen-nsf-independent)
        python tools/cache_official_audio.py nsf-audio --flac
        CUDA_VISIBLE_DEVICES= taskset -c 8,9 "$root/env/diarizen-independent/bin/python" recipes/ami.py diarizen-v2 nsf "$out/diarizen-v2-independent-nsf" --resume --diarizen-batch 4
        python tools/results.py --model diarizen
        ;;
    nemo-primary|nemo-independent)
        python tools/cache_official_audio.py nsf-audio --flac
        python -u tools/run_nemo_latencies.py ali-near sdm ihm nsf-sc "${repeat[@]}"
        restore_nemo_headset_inputs
        python tools/results.py --model nemotron
        ;;
    nemo-audit)
        python tools/cache_official_audio.py nsf-audio --flac
        restore_nemo_headset_inputs
        python -u tools/verify_nemo_public_runs.py --wait --publish-results
        ;;
    nemo-nsf-mhm)
        python tools/cache_official_audio.py nsf-audio --flac
        restore_nemo_headset_inputs
        python tools/run_nemo_latencies.py nsf-mhm
        python tools/run_nemo_latencies.py nsf-mhm --independent
        python tools/results.py --model nemotron
        ;;
    dicow-ami-primary|dicow-ami-independent)
        export DICOW_COMPACT_CTC=1
        if [[ $role == primary ]]; then
            python -u tools/run_dicow_primary.py oracle --datasets ami-ihm --wait-inputs --checkpoint-speaker-batches
        else
            "$root/env/dicow-independent/bin/python" -u recipes/dicow_batches.py "$root/data/manifests/ami/ami-ihm-mix_cutset_test.jsonl.gz" "$out/dicow-independent-ami-ihm-oracle-native" --expected 16 --group-size 1 --checkpoint-speaker-batches
            python tools/results.py --model dicow
        fi
        ;;
    dicow-meetings-primary)
        export DICOW_COMPACT_CTC=1
        common=(--cache-cut-features --checkpoint-speaker-batches --wait-inputs)
        python -u tools/run_dicow_primary.py predicted --datasets ami-sdm "${common[@]}"
        python -u tools/run_dicow_primary.py oracle --datasets ami-sdm "${common[@]}"
        python -u tools/run_dicow_primary.py predicted --datasets ami-ihm "${common[@]}"
        python -u tools/run_dicow_primary.py oracle --datasets nsf "${common[@]}"
        python -u tools/run_dicow_primary.py predicted --datasets nsf "${common[@]}"
        ;;
    dicow-aligned-mixtures-primary)
        export DICOW_COMPACT_CTC=1
        python -u tools/run_dicow_primary.py predicted --datasets lsmix-1 lsmix-2 lsmix-3 libri2-clean libri3-clean libri2-both libri3-both --wait-inputs --cache-cut-features --checkpoint-speaker-batches
        ;;
    dicow-all-independent)
        DICOW_COMPACT_CTC=1 DICOW_CACHE_CUT_FEATURES=1 python -u tools/repeat_dicow.py
        ;;
    dicow-mixtures-primary)
        DICOW_COMPACT_CTC=1 python -u tools/run_dicow_primary.py oracle --datasets lsmix-1 lsmix-2 lsmix-3 libri2-clean libri3-clean --cache-cut-features --wait-inputs --checkpoint-speaker-batches
        ;;
    dicow-lsmix1-independent)
        export DICOW_COMPACT_CTC=1 DICOW_CACHE_CUT_FEATURES=1
        "$root/env/dicow-independent/bin/python" -u recipes/dicow_batches.py "$root/data/manifests/librispeechmix/librispeechmix_cutset_test-clean-1mix.jsonl.gz" "$out/dicow-independent-lsmix-1-oracle-native" --expected 2620 --group-size 32 --checkpoint-speaker-batches
        python tools/results.py --model dicow
        ;;
    dicow-mixture-masks-independent)
        nice -n 8 taskset -c 12,13 python -u tools/repeat_dicow.py --prepare-mixture-masks
        ;;
    dicow-wham-inputs)
        python -u tools/cache_wham_test.py
        "$data_python" -u tools/prepare_wham_test.py
        python -u tools/cache_wham_test.py
        for speakers in 2 3; do
            "$root/env/dicow-paper/bin/python" tools/restore_dicow_librimix_noise.py "$speakers" --restore-only
        done
        ;;
    dicow-noisy-primary)
        DICOW_COMPACT_CTC=1 python -u tools/run_dicow_primary.py oracle --datasets libri2-both libri3-both --cache-cut-features --wait-inputs --checkpoint-speaker-batches
        ;;
    dixtral-asr-primary|dixtral-asr-independent)
        decoder="$root/env/dixtral-gpu/bin/python"
        if [[ $role == independent ]]; then decoder="$root/env/dixtral-independent/bin/python"; fi
        "$decoder" tools/dixtral_torch210_runtime.py build "${repeat[@]}"
        python -u tools/run_dixtral_asr.py --pinned-runtime "${repeat[@]}" lsmix-1 ami-sdm nsf lsmix-2 lsmix-3
        ;;
    spatex-fixed|spatex-matched)
        if [[ $job == spatex-fixed ]]; then
            nice -n 5 taskset -c 11 python tools/spatex_figure2.py cpu
        else
            nice -n 5 taskset -c 10 python tools/spatex_figure2.py matched-independent
        fi
        ;;
    moss-aishell-primary|moss-aishell-independent|moss-ali-primary|moss-ali-independent)
        decoder="$root/env/moss/bin/python"
        folder="$out/moss-ali-mean"
        dataset=alimeeting
        options=()
        if [[ $role == independent ]]; then
            decoder="$root/env/moss-independent/bin/python"
            folder="$out/moss-alimeeting-independent"
        fi
        if [[ $job == moss-aishell-* ]]; then
            dataset=aishell
            options=(--aishell-original)
            folder="$out/moss-aishell-original"
            if [[ $role == independent ]]; then folder="$folder-independent"; fi
        fi
        pending_indices=$("$decoder" recipes/moss_release_eval.py "$dataset" "$folder" --list-pending "${options[@]}")
        for index in $pending_indices; do
            flock "$root/large-gpu.lock" python recipes/scheduled_gpu.py "$decoder" -u recipes/moss_release_eval.py "$dataset" "$folder" --start "$index" --count 1 "${options[@]}"
        done
        "$decoder" recipes/moss_release_eval.py "$dataset" "$folder" --score "${options[@]}"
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
