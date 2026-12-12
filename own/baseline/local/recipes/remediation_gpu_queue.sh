#!/usr/bin/env bash
# Independent audit remediation: the GPU queue (audit/REMEDIATION.md, "GPU remediation queue"). Starts after the two running
# DiCoW decode workers. Every step holds both GPU leases inside its own tools, and every step's exit code is recorded.
# A step that fails stops itself (its tools stop at the first failure) and is reported as FAILED. Independent later steps
# still run, and the queue exits non-zero if any step failed. Nothing here changes a verdict: tools/results.py decides
# statuses from the evidence the steps write.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-remediation-gpu bash recipes/remediation_gpu_queue.sh
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
failed=()
step() { local name=$1; shift; echo "== $(date '+%F %T') start: $name"; "$@"; local code=$?; echo "== $(date '+%F %T') end: $name exit $code";
         [ $code -eq 0 ] || failed+=("$name"); }
while systemctl --user is-active --quiet strict-dicow-watchdog.service night-dicow-w1.service night-dicow-w2.service; do sleep 60; done
step "score the finished DiCoW decodes" bash -c 'python3 tools/results.py --model dicow && python3 tools/status_levels.py'

# 1. Dixtral: the 8-process batch composition, whole LibriSpeechMix splits (about 3 h)
step "dixtral launcher control" python3 -u tools/dixtral_launcher_control.py lsmix-1 lsmix-2 lsmix-3

# 2. Nemotron: allocator smoke test, controls, feature equivalence, representatives, then the card runs (about 7 h)
L=(flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock")
step "nemotron allocator smoke cu13" "${L[@]}" python3 -u tools/nemo_managed.py smoke cu13
step "nemotron allocator smoke cu12" "${L[@]}" python3 -u tools/nemo_managed.py smoke cu12
step "nemotron controls" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4:control-default cu13:sdm:30.4:control-managed \
    cu12:sdm:30.4:control-default cu12:sdm:30.4:control-managed
features=()
for c in sdm ali-far nsf-sc ihm ali-near; do for s in cu13 cu12; do features+=("nemo-official-cu13-$c-30.4@$s"); done; done
step "nemotron feature equivalence" python3 -u tools/nemo_full_batch_features.py "${features[@]}"
step "nemotron representatives and card equivalence" python3 -u tools/nemo_card_full_runs.py cu13:nsf-sc:30.4 cu13:sdm:30.4 \
    cu13:nsf-sc:30.4:card-managed cu12:nsf-sc:30.4 cu12:nsf-sc:30.4:card-managed
rest=(cu13:sdm:1.04 cu13:sdm:0.64 cu13:sdm:0.32 cu13:ali-far:30.4 cu13:ali-far:1.04 cu13:ali-far:0.64 cu13:ali-far:0.32
      cu13:nsf-sc:1.04 cu13:nsf-sc:0.64 cu13:nsf-sc:0.32)
for c in sdm ali-far; do for l in 30.4 1.04 0.64 0.32; do rest+=("cu12:$c:$l"); done; done
rest+=(cu12:nsf-sc:1.04 cu12:nsf-sc:0.64 cu12:nsf-sc:0.32)
for s in cu13 cu12; do for c in ihm ali-near; do for l in 30.4 1.04 0.64 0.32; do rest+=("$s:$c:$l"); done; done; done
step "nemotron card runs" python3 -u tools/nemo_card_full_runs.py "${rest[@]}"

# 3. SPATEX: the official default batch 8 on 4ch fixed, then the spatial scoring (about 2 h; independent reproduction only)
G=("${L[@]}" "$r/env/spatex-gpu/bin/python")
step "spatex table default-batch cuda 1_4ch_fixed" "${G[@]}" recipes/spatex_recovered_table.py 1_4ch_fixed --count 500 --device cuda --default-batch
step "spatex spatial cuda 1_4ch_fixed pilot" "${G[@]}" recipes/spatex_score_table_waveforms.py 1_4ch_fixed --count 2 --device cuda
step "spatex spatial cuda 1_4ch_fixed" "${G[@]}" recipes/spatex_score_table_waveforms.py 1_4ch_fixed --count 500 --device cuda
step "spatex spatial cuda 3_var_match" "${G[@]}" recipes/spatex_score_table_waveforms.py 3_var_match --count 500 --device cuda
step "spatex per-scene comparison" bash -c "python3 tools/spatex_golden_compare.py && CUDA_VISIBLE_DEVICES= $r/env/spatex-gpu/bin/python -I tools/spatex_ditd_flip_check.py 1_4ch_fixed"

# 4. DiariZen at the release batch 32, both installations (about 23 h)
step "diarizen batch 32" bash recipes/remediation_diarizen_batch32.sh

# 5-6. DiCoW: the untouched official tree on the whole oracle conditions, official installation a then b (about 22 h)
for installation in a b; do
    for run in dicow-ami-sdm-oracle-ctc-native dicow-ami-ihm-oracle-ctc-native dicow-lsmix-1-oracle-ctc-native dicow-lsmix-2-oracle-ctc-native; do
        step "dicow official $installation $run" python3 -u tools/dicow_official_full.py "$run" --installation "$installation"
    done
done

step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
echo "== remediation queue done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
