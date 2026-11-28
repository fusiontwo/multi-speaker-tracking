#!/usr/bin/env bash
# Controlled equivalence checks against the authors' official code and environments (2026-11-28 afternoon), in priority order.
# Each tool takes its own GPU lease(s); a failed step is logged and the queue continues.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-official-equivalence bash recipes/official_equivalence_queue.sh
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
cd "$base"
export HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
step() { echo "== $(date +%T) $1"; shift; "$@" || echo "FAILED (exit $?) $(date +%T)"; }

# 1. DiCoW: release-pinned torch 2.7.0 + untouched commit against the production path (torch 2.8.0 + patched tree).
step "dicow torch 2.7.0, Libri2Mix both oracle" env DICOW_OFFICIAL_ENV=dicow-official-torch270 \
    python3 tools/dicow_official_tree_check.py torch270-libri2-both-oracle dicow-libri2-both-oracle-ctc-native group-00000 --first 32
step "dicow torch 2.7.0, LibriSpeechMix 2 oracle" env DICOW_OFFICIAL_ENV=dicow-official-torch270 \
    python3 tools/dicow_official_tree_check.py torch270-lsmix-2-oracle dicow-lsmix-2-oracle-ctc-native group-00320 --first 32
step "dicow torch 2.7.0, LibriSpeechMix 2 DiariZen" env DICOW_OFFICIAL_ENV=dicow-official-torch270 \
    python3 tools/dicow_official_tree_check.py torch270-lsmix-2-diar dicow-lsmix-2-diar-direct-ctc-native group-00000 --first 32

# 2. Dixtral: README command with its own load path (Voxtral base + DiCoW FDDT preload + Dixtral_QA reinit).
step "dixtral README load path" python3 tools/dixtral_readme_command_check.py \
    dixtral-asr-torch210-lsmix-2-primary group-00000 dixtral-asr-torch210-nsf-primary group-00060

# 3. DiariZen: README call at the hub batch size 32 against the stored batch-4 outputs (same input samples, GPU, torch 2.8.0).
step "diarizen batch 32 vs 4" env PYTHONPATH="$r/src/diarizen" flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock" \
    "$r/env/diarizen-gpu/bin/python" tools/diarizen_official_call_check.py \
    diarizen-aishell4-sox L_R004S02C01 diarizen-independent-aishell4 L_R004S02C01 diarizen-aishell4-soxr L_R004S02C01 \
    diarizen-gpu-batch4-sdm EN2002b diarizen-gpu-batch4-sdm IS1009b diarizen-gpu-batch4-sdm ES2004a

# 4. DiCoW: untouched commit (production torch 2.8.0) on the other dataset types and inference paths.
step "dicow pristine, LibriSpeechMix 3 oracle" python3 tools/dicow_official_tree_check.py lsmix-3-oracle dicow-lsmix-3-oracle-ctc-native group-00000 --first 32
step "dicow pristine, Libri2Mix clean oracle" python3 tools/dicow_official_tree_check.py libri2-clean-oracle dicow-libri2-clean-oracle-ctc-native group-00000 --first 32
step "dicow pristine, LibriSpeechMix 2 DiariZen" python3 tools/dicow_official_tree_check.py lsmix-2-diar dicow-lsmix-2-diar-direct-ctc-native group-00000 --first 32
step "dicow pristine, LibriSpeechMix 1 oracle" python3 tools/dicow_official_tree_check.py lsmix-1-oracle dicow-lsmix-1-oracle-ctc-native group-00032 --first 32
step "dicow pristine, NOTSOFAR oracle, one session" python3 tools/dicow_official_tree_check.py nsf-oracle dicow-nsf-oracle-ctc-native group-00000 --first 1

# 5. Dixtral: paper-period decoding profile of the authors' development branch (dec_gt.yaml: 2000 new tokens, batch 4),
#    released checkpoint and README load path, on four NOTSOFAR cuts including the loop session.  Diagnostic only.
step "dixtral paper-period profile" python3 tools/dixtral_readme_command_check.py --tag paper-period-profile \
    --extra training.generation_max_length=2000 --extra training.per_device_eval_batch_size=4 \
    dixtral-asr-torch210-nsf-primary group-00060+group-00062

# 6. MOSS: the earlier public weight file (HF revision 6fd61651, sha256 5b591a5d...) on a Podcast recording the pinned
#    file stops early on (1,845.66 s of 2,827 s), with the unmodified official CLI.
step "moss earlier weights, Podcast val_000011" flock "$r/large-gpu.lock" "$r/env/moss/bin/mtd-subtitle" \
    "$r/data/moss-google/validation/audio/val_000011.wav" --model "$r/models/moss-6fd6165" \
    --out-dir "$r/outputs/moss-6fd6165-cli/val_000011" --max-new-tokens 65536
echo "== queue done $(date +%T)"
