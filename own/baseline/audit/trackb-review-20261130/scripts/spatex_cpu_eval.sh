#!/usr/bin/env bash
# Reviewer numeric control (not the registered result): the README evaluator with --detailed on the Track B test sets,
# CPU float32 in the PINNED env (env/spatex: torch 2.4.1+cpu, Python 3.8), one subset per experiment dir so that the
# per-sample CSVs do not collide. Experiment dirs live in the audit folder (absolute experiment path), so nothing is
# written to the official tree (PYTHONDONTWRITEBYTECODE=1; tree status compared before/after).
set -uo pipefail
r=/home/yereum/speech-official-XyMSS1
tree=$r/src/spatex
ts=$r/outputs/spatex-trackb-20261130/Testset
out=/home/yereum/proj/multi-speaker/own/baseline/audit/trackb-review-20261130/out/spatex-cpu-eval
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
before=$(git -C "$tree" status --porcelain --untracked-files=all --ignored | sha256sum)
mkdir -p "$out"
for s in 4_var_unmatch 3_var_match 1_4ch_fixed; do
    exp=$out/exp-$s
    mkdir -p "$exp"
    ln -sfn "$tree/checkpoints/spatex_variable.pt" "$exp/85.pt"
    ln -sfn "$tree/configs/spatex_variable.json" "$exp/config.json"
    echo "== $(date '+%F %T') start $s"
    (cd "$tree" && nice -n 10 "$r/env/spatex/bin/python" -m src.training.run_testsets "$exp" \
        --testset_root "$ts" --segment seg_2s --subsets "$s" --checkpoint 85.pt --paper_metrics \
        --out_root "$out/metrics" --detailed --detailed_out_root "$out/detailed") 2>&1 | tr '\r' '\n' | grep -v '%|'
    echo "== $(date '+%F %T') end $s"
done
after=$(git -C "$tree" status --porcelain --untracked-files=all --ignored | sha256sum)
[ "$before" = "$after" ] && echo "tree status unchanged" || echo "TREE STATUS CHANGED"
