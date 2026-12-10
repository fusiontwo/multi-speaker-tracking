#!/usr/bin/env bash
# SPATEX on the authors' released test sets (PROTOCOL.md "Registered 2026-12-02 01:42 KST"). New inference, installation A
# (env/spatex-gpu) then B (env/spatex-gpu-b), official tree 9d0cd2d5 clean, released 85.pt.
#   1. run_testsets (README command) on 1_4ch_fixed 3_var_match 4_var_unmatch with experiment spatex_variable (loader budget 8),
#      on 9ch_* with spatex_variable_budget9 and on 10ch_* with spatex_variable_budget10 (released config, only
#      test_data.max_n_mics changed to the subset's meta value); --detailed per-scene export.
#   2. eval_doa_preservation: offset 0 on all 7 subsets, offsets +-5/10/15 on 1_4ch_fixed; --max_n_mics = subset meta value;
#      label caches built before on CPU (recipes/spatex_official_20261202_labels.sh); 2 parallel processes.
# Every GPU step holds both leases: flock large-gpu.lock flock dicow-second-gpu.lock.
#   setsid nohup bash recipes/spatex_official_20261202_gpu.sh >> .artifacts/outputs/spatex-official-20261202/logs/gpu.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
R=/home/yereum/speech-official-XyMSS1
tree=$R/src/spatex
O=$R/outputs/spatex-official-20261202
D=$R/data/spatex-official-testsets-e644e84
leases=(flock "$R/large-gpu.lock" flock "$R/dicow-second-gpu.lock")
checkpoint=$tree/checkpoints/spatex_variable.pt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TORIO_USE_FFMPEG_VERSION=5
say() { echo "== $(date '+%F %T') $*"; }
trap 'touch "$O/GPU_DONE"; say "GPU_DONE created"' EXIT
memok() { local a; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 10 ] || { say "MemAvailable ${a} GiB < 10: stop"; return 1; }; }
check_tree() {
    [ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
        && [ "$(sha256sum < "$checkpoint" | cut -c1-64)" = 99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815 ] \
        && cmp -s "$checkpoint" "$tree/experiments/spatex_variable/85.pt" \
        && cmp -s "$checkpoint" "$tree/experiments/spatex_variable_budget9/85.pt" \
        && cmp -s "$checkpoint" "$tree/experiments/spatex_variable_budget10/85.pt" \
        && cmp -s "$tree/configs/spatex_variable.json" "$tree/experiments/spatex_variable/config.json" \
        && "$R/env/spatex-gpu/bin/python" -I -c '
import json, sys
t = sys.argv[1]; a = json.load(open(t + "/configs/spatex_variable.json"))
for b in (9, 10):
    c = json.load(open(t + "/experiments/spatex_variable_budget%d/config.json" % b))
    assert c["test_data"].pop("max_n_mics") == b and a["test_data"].pop("max_n_mics") == 8
    assert c == a, b
    a["test_data"]["max_n_mics"] = 8
' "$tree"
}
check_tree || { say "official tree, checkpoint or budget configs differ: stop"; exit 1; }
(cd "$D/extracted" && sha256sum --quiet -c "$D/files.sha256") || { say "released test sets differ from files.sha256: stop"; exit 1; }
say "preconditions met: tree 9d0cd2d5 clean, 85.pt sha ok, budget configs differ only in max_n_mics, 14,007 released files verified"
budget() { case $1 in 9ch_*) echo 9;; 10ch_*) echo 10;; *) echo 8;; esac; }
doa_job() {  # $1 python, $2 eval dir, $3 subset, $4 offset
    local py=$1 E=$2 subset=$3 off=$4 dest
    dest=$E/doa-$subset/offset-$(printf '%+d' "$off")
    mkdir -p "$dest"
    printf 'cwd=%s python=%s subset=%s offset=%s max_n_mics=%s\n' "$tree" "$py" "$subset" "$off" "$(budget $subset)" > "$dest.command"
    (cd "$tree" && nice -n 10 "$py" -m src.training.eval_doa_preservation spatex_variable --offsets "$off" --pretrain_path "$checkpoint" \
        --output_root "$dest" --project_root "$tree" --testset "$O/Testset/seg_2s/$subset" --num_samples 500 \
        --max_n_mics "$(budget $subset)" --label_cache "$E/doa-$subset/labels.csv" --device cuda:0 --n_workers 0 --batch_size 2) > "$dest.log" 2>&1
    echo "$subset $off exit $?" >> "$E/doa-exit-codes.txt"
}
run_group() {
    local py=$1 E=$2 job
    for job in "1_4ch_fixed 0" "3_var_match 0" "4_var_unmatch 0" "9ch_match 0" "9ch_unmatch 0" "10ch_match 0" "10ch_unmatch 0" \
               "1_4ch_fixed -5" "1_4ch_fixed 5" "1_4ch_fixed -10" "1_4ch_fixed 10" "1_4ch_fixed -15" "1_4ch_fixed 15"; do
        doa_job "$py" "$E" ${job% *} ${job#* } &
        while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
    done
    wait
}
export -f doa_job run_group budget
export tree O checkpoint

status=0
for I in A B; do
    case $I in A) py=$R/env/spatex-gpu/bin/python ;; B) py=$R/env/spatex-gpu-b/bin/python ;; esac
    E=$O/eval-$I
    for s in 1_4ch_fixed 3_var_match 4_var_unmatch 9ch_match 9ch_unmatch 10ch_match 10ch_unmatch; do
        [ -s "$E/doa-$s/labels.csv" ] || { say "label cache $I $s missing: stop"; exit 1; }
    done
    memok || { status=1; break; }
    say "installation $I: $py"
    (cd "$tree" && "${leases[@]}" nice -n 10 "$py" -c 'import sys, torch; print(sys.executable, sys.version.split()[0], torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.is_available(), torch.cuda.get_device_name(0))') > "$E/cuda-check.txt" 2>&1
    cat "$E/cuda-check.txt"
    for spec in "spatex_variable 1_4ch_fixed 3_var_match 4_var_unmatch" "spatex_variable_budget9 9ch_match 9ch_unmatch" \
                "spatex_variable_budget10 10ch_match 10ch_unmatch"; do
        set -- $spec; exp=$1; shift
        say "$I start: run_testsets $exp $*"
        (cd "$tree" && "${leases[@]}" nice -n 10 "$py" -m src.training.run_testsets "$exp" --testset_root "$O/Testset" --segment seg_2s \
            --subsets "$@" --checkpoint 85.pt --paper_metrics --out_root "$E/run_testsets" --use_cuda --gpu_ids 0 --n_workers 0 \
            --detailed --detailed_out_root "$E/per_scene") > "$E/run_testsets-$exp.log" 2>&1
        say "$I end: run_testsets $exp exit $?"
        grep -q "Failed on" "$E/run_testsets-$exp.log" && { say "$I: run_testsets $exp reported a failure"; status=1; }
    done
    memok || { status=1; break; }
    say "$I start: eval_doa_preservation, 13 runs, 2 parallel single-thread processes under one lease acquisition"
    rm -f "$E/doa-exit-codes.txt"
    (cd "$tree" && "${leases[@]}" bash -c 'run_group "$1" "$2"' run_group "$py" "$E")
    sort "$E/doa-exit-codes.txt"
    say "$I end: eval_doa_preservation"
    grep -q -v ' exit 0$' "$E/doa-exit-codes.txt" && { say "$I: a DOA run failed"; status=1; }
done
check_tree && say "tree still clean" || { say "official tree changed during the run"; status=1; }
exit $status
