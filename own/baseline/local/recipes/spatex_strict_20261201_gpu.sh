#!/usr/bin/env bash
# SPATEX Strict attempt on recovered-rule scenes (PROTOCOL.md "Registered 2026-12-01 03:01 KST", user decision CE1, POST HOC):
# GPU evaluation, installation A (env/spatex-gpu) then installation B (env/spatex-gpu-b), on the scenes in
# outputs/spatex-strict-20261201/Testset, only after the identity checks (i)-(iii) passed and the thread control (iv) ran.
# Every GPU command runs under both leases: flock large-gpu.lock flock dicow-second-gpu.lock <cmd>. When all GPU work is done
# (or the script stops), GPU_DONE is created so the paused DiCoW queue resumes (recipes/gpu_boundary_spatex_strict_20261201.sh).
#   1. official evaluator, README command: python -m src.training.run_testsets spatex_variable --testset_root <Testset>
#      --segment seg_2s --subsets 1_4ch_fixed 3_var_match --checkpoint 85.pt --paper_metrics --out_root <dir> --use_cuda
#      --gpu_ids 0 (release eval_batch_size 8 and AMP float16 defaults; --n_workers 0 for the 4-thread CPU limit: data
#      loading of saved WAVs only, no numeric effect).
#   2. eval_doa_mismatch as the registration names it, for the +-5/10/15 deg cue errors (its own defaults: batch 2).
#   3. eval_doa_preservation as tools/spatex_figure2.py ran it: SRP-PHAT label cache built first (CPU, before this script),
#      one run per offset, --n_workers 0 --batch_size 2, no AMP (script default), explicit checkpoint path;
#      1_4ch_fixed offsets 0, +-5, +-10, +-15 (Figure 2 / DOA drift / cue errors), 3_var_match offset 0 (DOA drift, Pres@5).
#      The eight runs of one installation run as four parallel single-thread processes inside one lease acquisition.
#   setsid nohup bash recipes/spatex_strict_20261201_gpu.sh >> .artifacts/outputs/spatex-strict-20261201/logs/gpu.log 2>&1 < /dev/null &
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
say() { echo "== $(date '+%F %T') $*"; }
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
say "preconditions met; tree 9d0cd2d5 clean; identity (i)-(iii) passed; thread control recorded; Testset manifest verified"

doa_job() {  # $1 python, $2 eval dir, $3 subset, $4 offset
    local py=$1 E=$2 subset=$3 off=$4 dest
    dest=$E/doa-$subset/offset-$(printf '%+d' "$off")
    mkdir -p "$dest"
    printf 'cwd=%s python=%s subset=%s offset=%s\n' "$tree" "$py" "$subset" "$off" > "$dest.command"
    (cd "$tree" && nice -n 10 "$py" -m src.training.eval_doa_preservation spatex_variable --offsets "$off" --pretrain_path "$checkpoint" \
        --output_root "$dest" --project_root "$tree" --testset "$O/Testset/seg_2s/$subset" --num_samples 500 \
        --label_cache "$E/doa-$subset/labels.csv" --device cuda:0 --n_workers 0 --batch_size 2) > "$dest.log" 2>&1
    echo "$subset $off exit $?" >> "$E/doa-exit-codes.txt"
}
run_group() {  # $1 python, $2 eval dir: the eight DOA runs, at most four at a time
    local py=$1 E=$2 job
    for job in "3_var_match 0" "1_4ch_fixed 0" "1_4ch_fixed -5" "1_4ch_fixed 5" "1_4ch_fixed -10" "1_4ch_fixed 10" \
               "1_4ch_fixed -15" "1_4ch_fixed 15"; do
        doa_job "$py" "$E" ${job% *} ${job#* } &
        while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n; done
    done
    wait
}
export -f doa_job run_group
export tree O checkpoint

status=0
for I in A B; do
    case $I in A) py=$R/env/spatex-gpu/bin/python ;; B) py=$R/env/spatex-gpu-b/bin/python ;; esac
    E=$O/eval-$I
    mkdir -p "$E"
    [ -s "$E/doa-1_4ch_fixed/labels.csv" ] && [ -s "$E/doa-3_var_match/labels.csv" ] || { say "label caches for $I missing: stop"; status=1; break; }
    say "installation $I: $py"
    (cd "$tree" && "${leases[@]}" nice -n 10 "$py" -c 'import sys, torch; print(sys.executable, sys.version.split()[0], torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.is_available(), torch.cuda.get_device_name(0))') > "$E/cuda-check.txt" 2>&1
    cat "$E/cuda-check.txt"
    say "$I start: run_testsets (official CUDA evaluator)"
    (cd "$tree" && "${leases[@]}" nice -n 10 "$py" -m src.training.run_testsets spatex_variable --testset_root "$O/Testset" --segment seg_2s \
        --subsets 1_4ch_fixed 3_var_match --checkpoint 85.pt --paper_metrics --out_root "$E/run_testsets" --use_cuda --gpu_ids 0 --n_workers 0) \
        > "$E/run_testsets.log" 2>&1
    say "$I end: run_testsets exit $?"
    say "$I start: eval_doa_mismatch as registered (+-5/10/15 deg)"
    (cd "$tree" && "${leases[@]}" nice -n 10 "$py" -m src.training.eval_doa_mismatch spatex_variable --project_root "$tree" \
        --testset "$O/Testset/seg_2s/1_4ch_fixed" --output_root "$E/doa-mismatch" --offsets -15 -10 -5 5 10 15 --num_samples 500 \
        --n_workers 0) > "$E/doa-mismatch.log" 2>&1
    say "$I end: eval_doa_mismatch exit $?"
    say "$I start: eval_doa_preservation, 8 runs, 4 parallel single-thread processes under one lease acquisition"
    rm -f "$E/doa-exit-codes.txt"
    (cd "$tree" && "${leases[@]}" bash -c 'run_group "$1" "$2"' run_group "$py" "$E")
    sort "$E/doa-exit-codes.txt"
    say "$I end: eval_doa_preservation"
    grep -q -v ' exit 0$' "$E/doa-exit-codes.txt" && { say "$I: a DOA run failed"; status=1; }
    [ -e "$O/MEMSTOP" ] && { say "MEMSTOP: stop"; status=1; break; }
done
check_tree && say "tree still clean" || { say "official tree changed during the run"; status=1; }
exit $status
