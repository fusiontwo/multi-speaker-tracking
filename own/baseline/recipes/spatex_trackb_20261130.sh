#!/usr/bin/env bash
# SPATEX Track B, "OFFICIAL MODEL — INDEPENDENT EVALUATION" (PROTOCOL.md 2026-11-30 registration; never a Strict PASS):
# the official generator's documented command (CPU, pinned env), then the official evaluator (GPU, both leases), then a SHA-256
# manifest. The official tree is not modified (checked before and after).
#   setsid nohup bash recipes/spatex_trackb_20261130.sh >> .artifacts/logs/spatex-trackb-20261130.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
tree=$r/src/spatex
out=$r/outputs/spatex-trackb-20261130
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
say() { echo "== $(date '+%F %T') $*"; }
check_tree() {
    [ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
        && cmp -s "$tree/checkpoints/spatex_variable.pt" "$tree/experiments/spatex_variable/85.pt" \
        && cmp -s "$tree/configs/spatex_variable.json" "$tree/experiments/spatex_variable/config.json"
}
check_tree || { say "official tree changed or experiments copy differs: stop"; exit 1; }
say "tree 9d0cd2d5 clean; checkpoint $(sha256sum "$tree/checkpoints/spatex_variable.pt" | cut -c1-16)"
mkdir -p "$out"
if [ ! -f "$out/Testset.done" ]; then
    say "start: build_testsets (official README command, pinned CPU env)"
    (cd "$tree" && nice -n 10 "$r/env/spatex/bin/python" -m src.training.build_testsets --librispeech_root "$r/data/libri-verified/LibriSpeech" \
        --out_root "$out/Testset" --segments 2 --num_samples 500 --subsets 1_4ch_fixed 3_var_match 4_var_unmatch) || { say "build failed"; exit 1; }
    (cd "$out" && find Testset -type f -print0 | sort -z | xargs -0 sha256sum > Testset.sha256) && touch "$out/Testset.done"
    say "end: build_testsets, $(wc -l < "$out/Testset.sha256") files"
fi
say "start: run_testsets (official evaluator, GPU, both leases)"
(cd "$tree" && flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock" "$r/env/spatex-gpu/bin/python" -m src.training.run_testsets spatex_variable \
    --testset_root "$out/Testset" --segment seg_2s --subsets 1_4ch_fixed 3_var_match 4_var_unmatch --checkpoint 85.pt --paper_metrics \
    --out_root "$out/metrics" --use_cuda --gpu_ids 0); code=$?
say "end: run_testsets exit $code"
check_tree && say "tree still clean" || { say "official tree changed during the run"; code=1; }
exit $code
