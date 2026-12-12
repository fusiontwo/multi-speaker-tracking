#!/usr/bin/env bash
# SPATEX Strict attempt 2026-12-01: resume of recipes/spatex_strict_20261201_gpu.sh after its first DOA group (installation A)
# lost 5 of 8 eval_doa_preservation runs to CUDA out-of-memory at start-up (4 parallel processes x ~4.4 GB > 15.5 GB). The
# outer script was stopped with SIGKILL (so it did not create GPU_DONE); its 3 surviving runs (1_4ch_fixed 0, -5, +5) finish
# under their own lease. The failed runs' logs are kept in eval-A/failed-oom-attempt1/. Commands and arguments are unchanged;
# only the number of parallel DOA processes drops from 4 to 2. This script then:
#   A: re-runs the 5 failed DOA runs (3_var_match 0; 1_4ch_fixed -10, +10, -15, +15);
#   B: cuda check, run_testsets, eval_doa_mismatch as registered, the 8 DOA runs;
# every GPU command under both leases, and GPU_DONE at the end (or on any exit).
#   setsid nohup bash recipes/spatex_strict_20261201_gpu_resume.sh >> .artifacts/outputs/spatex-strict-20261201/logs/gpu.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/.." && pwd -P)
R=$(readlink -f "$base/.artifacts")
tree=$R/src/spatex
O=$R/outputs/spatex-strict-20261201
leases=(flock "$R/large-gpu.lock" flock "$R/dicow-second-gpu.lock")
checkpoint=$tree/checkpoints/spatex_variable.pt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
say() { echo "== $(date '+%F %T') [resume] $*"; }
done_gpu() { touch "$O/GPU_DONE"; say "GPU_DONE created"; }
trap done_gpu EXIT
check_tree() {
    [ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
        && cmp -s "$checkpoint" "$tree/experiments/spatex_variable/85.pt" \
        && cmp -s "$tree/configs/spatex_variable.json" "$tree/experiments/spatex_variable/config.json" \
        && [ "$(sha256sum < "$checkpoint" | cut -c1-64)" = 99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815 ]
}
[ -e "$O/MEMSTOP" ] && { say "MEMSTOP present: stop"; exit 1; }
check_tree || { say "official tree changed or experiments copy differs: stop"; exit 1; }
python3 -c "import json,sys; d=json.load(open('$O/records/identity-main.json')); sys.exit(0 if d['passed_i_to_iii'] is True else 1)" \
    || { say "identity checks (i)-(iii) not passed: no evaluation"; exit 1; }
[ -s "$O/records/identity-thread-control.json" ] || { say "thread control (iv) missing: no evaluation"; exit 1; }
(cd "$O" && sha256sum --quiet -c Testset.sha256) || { say "Testset differs from its manifest: stop"; exit 1; }
say "preconditions met"

doa_job() {  # $1 python, $2 eval dir, $3 subset, $4 offset, $5 exit-code file (same arguments as recipes/spatex_strict_20261201_gpu.sh)
    local py=$1 E=$2 subset=$3 off=$4 codes=$5 dest
    dest=$E/doa-$subset/offset-$(printf '%+d' "$off")
    [ -e "$dest.log" ] && { echo "$subset $off refused: $dest.log exists" >> "$codes"; return; }
    mkdir -p "$dest"
    printf 'cwd=%s python=%s subset=%s offset=%s\n' "$tree" "$py" "$subset" "$off" > "$dest.command"
    (cd "$tree" && nice -n 10 "$py" -m src.training.eval_doa_preservation spatex_variable --offsets "$off" --pretrain_path "$checkpoint" \
        --output_root "$dest" --project_root "$tree" --testset "$O/Testset/seg_2s/$subset" --num_samples 500 \
        --label_cache "$E/doa-$subset/labels.csv" --device cuda:0 --n_workers 0 --batch_size 2) > "$dest.log" 2>&1
    echo "$subset $off exit $?" >> "$codes"
}
run_group() {  # $1 python, $2 eval dir, $3 exit-code file, then "subset offset" jobs; at most 2 at a time
    local py=$1 E=$2 codes=$3 job
    shift 3
    for job in "$@"; do
        doa_job "$py" "$E" ${job% *} ${job#* } "$codes" &
        while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
    done
    wait
}
export -f doa_job run_group
export tree O checkpoint

status=0
# Installation A: the five failed runs.
pyA=$R/env/spatex-gpu/bin/python
say "A start: re-run of the 5 DOA runs lost to CUDA OOM (2 parallel processes); waits for the leases held by the 3 surviving runs"
(cd "$tree" && "${leases[@]}" bash -c 'run_group "$@"' run_group "$pyA" "$O/eval-A" "$O/eval-A/doa-exit-codes-resume.txt" \
    "3_var_match 0" "1_4ch_fixed -10" "1_4ch_fixed 10" "1_4ch_fixed -15" "1_4ch_fixed 15")
cat "$O/eval-A/doa-exit-codes.txt" "$O/eval-A/doa-exit-codes-resume.txt"
say "A end: DOA re-runs"
grep -q -v ' exit 0$' "$O/eval-A/doa-exit-codes-resume.txt" && { say "A: a DOA re-run failed"; status=1; }
[ "$(grep -c ' exit 0$' "$O/eval-A/doa-exit-codes.txt")" = 3 ] || { say "A: the 3 surviving first-attempt runs did not all exit 0"; status=1; }
[ -e "$O/MEMSTOP" ] && { say "MEMSTOP: stop"; exit 1; }

# Installation B: everything.
py=$R/env/spatex-gpu-b/bin/python
E=$O/eval-B
[ -s "$E/doa-1_4ch_fixed/labels.csv" ] && [ -s "$E/doa-3_var_match/labels.csv" ] || { say "label caches for B missing: stop"; exit 1; }
say "installation B: $py"
(cd "$tree" && "${leases[@]}" nice -n 10 "$py" -c 'import sys, torch; print(sys.executable, sys.version.split()[0], torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.is_available(), torch.cuda.get_device_name(0))') > "$E/cuda-check.txt" 2>&1
cat "$E/cuda-check.txt"
say "B start: run_testsets (official CUDA evaluator)"
(cd "$tree" && "${leases[@]}" nice -n 10 "$py" -m src.training.run_testsets spatex_variable --testset_root "$O/Testset" --segment seg_2s \
    --subsets 1_4ch_fixed 3_var_match --checkpoint 85.pt --paper_metrics --out_root "$E/run_testsets" --use_cuda --gpu_ids 0 --n_workers 0) \
    > "$E/run_testsets.log" 2>&1
say "B end: run_testsets exit $?"
say "B start: eval_doa_mismatch as registered (+-5/10/15 deg)"
(cd "$tree" && "${leases[@]}" nice -n 10 "$py" -m src.training.eval_doa_mismatch spatex_variable --project_root "$tree" \
    --testset "$O/Testset/seg_2s/1_4ch_fixed" --output_root "$E/doa-mismatch" --offsets -15 -10 -5 5 10 15 --num_samples 500 \
    --n_workers 0) > "$E/doa-mismatch.log" 2>&1
say "B end: eval_doa_mismatch exit $?"
say "B start: eval_doa_preservation, 8 runs, 2 parallel single-thread processes under one lease acquisition"
(cd "$tree" && "${leases[@]}" bash -c 'run_group "$@"' run_group "$py" "$E" "$E/doa-exit-codes.txt" \
    "3_var_match 0" "1_4ch_fixed 0" "1_4ch_fixed -5" "1_4ch_fixed 5" "1_4ch_fixed -10" "1_4ch_fixed 10" "1_4ch_fixed -15" "1_4ch_fixed 15")
sort "$E/doa-exit-codes.txt"
say "B end: eval_doa_preservation"
grep -q -v ' exit 0$' "$E/doa-exit-codes.txt" && { say "B: a DOA run failed"; status=1; }
check_tree && say "tree still clean" || { say "official tree changed during the run"; status=1; }
exit $status
