#!/usr/bin/env bash
# GPU schedule for baseline completion (2026-11-28 from 15:45 KST); replaces the unfinished part of
# official_equivalence_queue.sh, whose exclusive steps held one lease while waiting for the other.
#   1. exclusive (both leases, nothing else started): DiariZen README call at GPU batch sizes; DiCoW official implementation
#      (release torch 2.7.0 + untouched commit) on the dataset types of its passing conditions not yet checked
#   2. Nemotron two-stack regression: cu13 on the large lease, cu12 on the second lease; then the literal and repeat controls
#   3. exclusive: DiCoW official implementation on the remaining dataset types
#   4. DiCoW decodes on both leases, two-speaker sets first
# Dropped from the old queue: the second LibriSpeechMix 2 DiariZen check (already byte-identical in the official environment),
# the Dixtral paper-period profile (meeting conditions are outside the Dixtral baseline) and MOSS (excluded).
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-baseline-completion bash recipes/baseline_completion_queue.sh [FROM_BLOCK]
# FROM_BLOCK (default 1) restarts at a block: 16:30 the queue was restarted at block 3 (waiting for the Nemotron units first),
# without the AMI DiariZen check, which had already run byte-identical as a separate job (15:48).
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
from=${1:-1}
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
cd "$base"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$r/hub" PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
step() { echo "== $(date +%T) $1"; shift; "$@" || echo "FAILED (exit $?) $(date +%T)"; }
await() { while systemctl --user is-active --quiet "$@"; do sleep 30; done; }
unit() { local name=$1; shift; systemctl --user reset-failed "$name.service" 2>/dev/null; systemd-run --user --collect --working-directory="$base" --unit="$name" --setenv=PATH="$PATH" \
    --setenv=HF_HUB_OFFLINE=1 --setenv=HF_HUB_CACHE="$r/hub" --setenv=PYANNOTE_METRICS_ENABLED=0 --setenv=OMP_NUM_THREADS=1 \
    --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 "$@"; }
# DiariZen README call (DiariZenPipeline.from_pretrained, hub configuration).  expandable_segments only changes how the
# caching allocator maps memory (the batch-32 OOM at 15:13 had 5.05 GiB reserved but unallocated); the batch-4 control
# against the stored batch-4 RTTMs shows whether it changes anything.
dz() { local batch=$1; shift; env PYTHONPATH="$r/src/diarizen" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${batch:+DIARIZEN_BATCH=$batch} \
    flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock" "$r/env/diarizen-gpu/bin/python" tools/diarizen_official_call_check.py "$@"; }
official() { env DICOW_OFFICIAL_ENV=dicow-official-torch270 python3 tools/dicow_official_tree_check.py "$@"; }
aishell="diarizen-aishell4-sox L_R004S02C01 diarizen-independent-aishell4 L_R004S02C01"

if (( from <= 1 )); then
await strict-diarizen-dither2
# 1. exclusive correctness checks
step "diarizen GPU README call, batch 4 control (expandable segments)" dz 4 $aishell
step "diarizen GPU README call, hub batch 32" dz "" $aishell diarizen-aishell4-soxr L_R004S02C01 \
    diarizen-gpu-batch4-sdm EN2002b diarizen-gpu-batch4-sdm IS1009b diarizen-gpu-batch4-sdm ES2004a
step "diarizen GPU README call, batch 16" dz 16 $aishell
step "diarizen GPU README call, batch 8" dz 8 $aishell
step "dicow official, LibriSpeechMix 1 oracle" official torch270-lsmix-1-oracle dicow-lsmix-1-oracle-ctc-native group-00032 --first 32
step "dicow official, AMI SDM oracle, session EN2002a" official torch270-ami-sdm-oracle dicow-ami-sdm-oracle-ctc-native group-00000 --first 1
fi

# 2. Nemotron regression of the earlier passes in both pinned stacks, then the card-command and repeat controls (cu13)
first="ihm:1.04 ihm:0.64 ihm:0.32 ali-near:1.04 ali-near:0.64 ali-near:0.32"
if (( from <= 2 )); then
echo "== $(date +%T) nemotron regression and controls"
unit strict-nemo-regression-a --setenv=NEMO_GPU_LOCK="$r/large-gpu.lock" /bin/bash -c \
    "python -u tools/night_nemo_official.py first $first >> $r/logs/night-nemo-regression-a.log 2>&1;
     python3 tools/nemo_official_controls.py literal nemo-official-cu13-sdm-30.4 nemo-official-cu13-sdm-1.04 >> $r/logs/nemo-official-controls.log 2>&1;
     python3 tools/nemo_official_controls.py repeat nemo-official-cu13-sdm-30.4 nemo-official-cu13-sdm-1.04 >> $r/logs/nemo-official-controls.log 2>&1"
unit strict-nemo-regression-b --setenv=NEMO_GPU_LOCK="$r/dicow-second-gpu.lock" /bin/bash -c \
    "python -u tools/night_nemo_official.py repeat ihm:30.4 $first >> $r/logs/night-nemo-regression-b.log 2>&1"
sleep 20
fi
await strict-nemo-regression-a strict-nemo-regression-b
echo "== $(date +%T) nemotron done"

# 3. exclusive: remaining dataset types
step "dicow official, LibriSpeechMix 3 oracle" official torch270-lsmix-3-oracle dicow-lsmix-3-oracle-ctc-native group-00000 --first 32
step "dicow official, Libri2Mix clean oracle" official torch270-libri2-clean-oracle dicow-libri2-clean-oracle-ctc-native group-00000 --first 32
step "dicow official, NOTSOFAR oracle, one session" official torch270-nsf-oracle dicow-nsf-oracle-ctc-native group-00000 --first 1

# 4. DiCoW decodes (two-speaker sets first), one worker per lease
items="lsmix-3:oracle libri2-clean:oracle libri2-clean:diar libri2-both:oracle libri2-both:diar lsmix-3:diar libri3-clean:oracle libri3-clean:diar libri3-both:oracle libri3-both:diar nsf:oracle nsf:diar"
for w in 1 2; do
    lock=$([[ $w == 1 ]] && echo "$r/large-gpu.lock" || echo "$r/dicow-second-gpu.lock")
    unit night-dicow-w$w --setenv=DICOW_CUDA_MEMORY_FRACTION=0.4 --setenv=DICOW_GROUP_SIZE=256 --setenv=DICOW_SESSION_GROUP_SIZE=16 \
        --setenv=DICOW_GPU_LOCK="$lock" /bin/bash -c "python -u tools/night_dicow_worker.py $items >> $r/logs/night-dicow-w$w.log 2>&1"
    sleep 8
done
echo "== queue done $(date +%T)"
