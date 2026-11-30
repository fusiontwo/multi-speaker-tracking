#!/usr/bin/env bash
# Reviewer: re-run the official generator command (README, defaults) in the pinned CPU env into the audit folder,
# then compare every file's SHA-256 with the Track B manifest. Read-only on the official tree (no bytecode written).
set -uo pipefail
r=/home/yereum/speech-official-XyMSS1
tree=$r/src/spatex
out=/home/yereum/proj/multi-speaker/own/baseline/audit/trackb-review-20261130/out/spatex-regen-omp1
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
before=$(git -C "$tree" status --porcelain --untracked-files=all --ignored | sha256sum)
date '+%F %T start'
(cd "$tree" && nice -n 10 "$r/env/spatex/bin/python" -m src.training.build_testsets --librispeech_root "$r/data/libri-verified/LibriSpeech" \
    --out_root "$out/Testset" --segments 2 --num_samples 500 --subsets 1_4ch_fixed 3_var_match 4_var_unmatch) 2>&1 | tr '\r' '\n' | grep -v '%|' 
(cd "$out" && find Testset -type f -print0 | sort -z | xargs -0 sha256sum > Testset.sha256)
date '+%F %T end'
after=$(git -C "$tree" status --porcelain --untracked-files=all --ignored | sha256sum)
[ "$before" = "$after" ] && echo "tree status unchanged" || echo "TREE STATUS CHANGED"
sha256sum "$out/Testset.sha256"
if cmp -s "$out/Testset.sha256" "$r/outputs/spatex-trackb-20261130/Testset.sha256"; then echo "MANIFEST IDENTICAL"; else echo "MANIFEST DIFFERS"; diff <(cat "$out/Testset.sha256") "$r/outputs/spatex-trackb-20261130/Testset.sha256" | head -20; fi
