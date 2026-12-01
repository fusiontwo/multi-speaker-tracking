#!/usr/bin/env bash
# Independent audit remediation (audit/machinery/FINDINGS.md M9): DiariZen at the release's own inference batch.
# Every earlier scored DiariZen run passed --diarizen-batch 4. The checkpoints' config.toml sets batch_size = 32, which fits this
# GPU when DiariZen runs alone, so batch 4 was not hardware-forced. This queue re-runs the 10 PROVISIONAL conditions with the
# unchanged release setting, in both installations, through the same runner without the override:
# - s80-md and s80-md-v2;
# - AMI SDM, AliMeeting, NOTSOFAR-1, MSDWild and VoxConverse;
# - A = env/diarizen-gpu and B = env/diarizen-independent.
# Each run holds both GPU leases and uses PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (allocator only), as the batch-32
# controls did. A finished run (dscore.txt with an OVERALL line) is not repeated. A failed run stops the queue.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-remediation-diarizen bash recipes/remediation_diarizen_batch32.sh
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
for model in diarizen diarizen-v2; do
    for corpus in sdm alimeeting nsf msdwild voxconverse; do
        for installation in a b; do
            if [ $installation = a ]; then env=diarizen-gpu; out=$r/outputs/$model-b32-$corpus; else env=diarizen-independent; out=$r/outputs/$model-independent-b32-$corpus; fi
            if grep -qs 'OVERALL' "$out/dscore.txt"; then echo "== done already: $(basename "$out")"; continue; fi
            echo "== $(date +%T) $model $corpus installation $installation -> $(basename "$out")"
            if ! PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock" \
                "$r/env/$env/bin/python" recipes/ami.py "$model" "$corpus" "$out" $([ -d "$out" ] && echo --resume) \
                >> "$r/logs/$(basename "$out").log" 2>&1; then
                echo "== FAILED $(date +%T): $(basename "$out") (log: $r/logs/$(basename "$out").log)"; exit 1
            fi
            grep -m1 'OVERALL' "$out/dscore.txt" || { echo "== FAILED: no OVERALL line in $out/dscore.txt"; exit 1; }
        done
    done
done
echo "== diarizen batch-32 queue done $(date +%T)"
