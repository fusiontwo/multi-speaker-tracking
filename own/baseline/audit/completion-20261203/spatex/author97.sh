#!/bin/bash
set -euo pipefail
checkpoint=$(realpath -e "${1:?author-provided fixed-4 weights}")
digest=${2:?provided SHA-256}
side=${3:?A or B}
base=$(cd "$(dirname "$0")/../../.." && pwd -P)
art=$(realpath "$base/.artifacts")
tree=$art/src/spatex
test "$digest" = "$(sha256sum "$checkpoint" | cut -d' ' -f1)"
test "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05
test -z "$(git -C "$tree" status --porcelain --untracked-files=no)"
case $side in A) py=$art/env/spatex-gpu/bin/python;; B) py=$art/env/spatex-gpu-b/bin/python;; *) exit 2;; esac
exp=spatex_fixed4_indep_reduced
cmp "$tree/configs/spatex_fixed4.json" "$tree/experiments/$exp/config.json"
sets=$art/data/spatex-official-testsets-e644e84
(cd "$sets/extracted" && sha256sum --quiet -c "$sets/files.sha256")
bench=$art/outputs/spatex-official-20261202
label_cache=$bench/eval-$side/doa-1_4ch_fixed/labels.csv
test -s "$label_cache"
out=$art/outputs/spatex-author97-$digest/$side
mkdir -p "$out"
cd "$tree"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5
run_stage() (
    name=$1
    shift
    exec 8<"$art/large-gpu.lock" 9<"$art/dicow-second-gpu.lock"
    flock 8
    flock 9
    if test -s "$out/$name.complete"; then return; fi
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
    test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 13000
    test "$(df -B1 --output=avail "$out" | tail -1)" -ge 43000000000
    dir=$(mktemp -d "$out/$name-XXXXXXXX")
    if test "$name" = benchmark; then
        "$py" -m src.training.run_testsets "$exp" --testset_root "$bench/Testset" --segment seg_2s --subsets 1_4ch_fixed \
            --checkpoint "$checkpoint" --paper_metrics --out_root "$dir/run_testsets" --use_cuda --gpu_ids 0 \
            --n_workers 0 --detailed --detailed_out_root "$dir/per_scene" >"$dir/run.log" 2>&1
    else
        "$py" -m src.training.eval_doa_preservation "$exp" --offsets "$1" --pretrain_path "$checkpoint" \
            --output_root "$dir/results" --project_root "$tree" --testset "$bench/Testset/seg_2s/1_4ch_fixed" \
            --num_samples 500 --max_n_mics 8 --label_cache "$label_cache" --device cuda:0 --n_workers 0 --batch_size 2 >"$dir/run.log" 2>&1
    fi
    printf '%s\n' "$dir" >"$out/$name.pending"
    mv "$out/$name.pending" "$out/$name.complete"
)
run_stage benchmark
for angle in 0 -5 5 -10 10 -15 15; do run_stage "offset-$angle" "$angle"; done
