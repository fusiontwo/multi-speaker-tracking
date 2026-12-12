#!/bin/bash
# GPU verification of trial batching.  NOT RUN: the GPU was booked while the CPU study was made, so the
# --device cuda path of equiv_driver.py is untested.  Run each block by hand when the card is free.
# Table 2 mixture 0004 is used because a verified deterministic 400-step baseline already exists for it:
#   .artifacts/outputs/arraydps-0004-full-deterministic-primary/recordings.json
#   seed 200400020, estimates_sha256 24fdf3a7eadbf8d527603d973680e5f1c2441f1690b4b4d6728b1f1c7d5805ad
set -euo pipefail
S=/tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/ca4196ac-e927-49b9-ac9f-e15e83153aad/scratchpad/arraydps
P=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/env/arraydps-gpu/bin/python
M=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/data/arraydps/merl-2mix-test/0004/mix.flac
SEEDS="200400020 200400021 200400022 200400023 200400024"     # Table 2, mixture 0004, trials 0-4
FULL="--device cuda --threads 1 --mixture $M --frames 0 --steps 400 --initialized-filter-step 100 --ref-loss-max-step 200 --state-every 50"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1      # as recipes/arraydps_spatial_benchmark.py

# 1. Deterministic kernels: is one batch of five bitwise equal to five official trials?
#    Trial 0 of the batch must print channel_one_sha256 24fdf3a7... (see traces/gpu-det-joint.json).
CUBLAS_WORKSPACE_CONFIG=:4096:8 $P -B $S/equiv_driver.py $FULL --deterministic --mode joint --seeds $SEEDS --out $S/traces/gpu-det-joint.npz
CUBLAS_WORKSPACE_CONFIG=:4096:8 $P -B $S/equiv_driver.py $FULL --deterministic --mode sequential --seeds $SEEDS --out $S/traces/gpu-det-seq.npz
$P -B $S/compare.py $S/traces/gpu-det-seq.npz $S/traces/gpu-det-joint.npz --steps --json $S/traces/cmp-gpu-det-seq-vs-joint.json

# 2. If block 1 is not bitwise equal: 'split' keeps the batched driver but calls the official guided score per
#    trial.  It must equal the sequential trace; the remaining difference then comes from batch-dependent kernels.
CUBLAS_WORKSPACE_CONFIG=:4096:8 $P -B $S/equiv_driver.py $FULL --deterministic --mode split --seeds $SEEDS --out $S/traces/gpu-det-split.npz
$P -B $S/compare.py $S/traces/gpu-det-seq.npz $S/traces/gpu-det-split.npz

# 3. Default (non-deterministic) kernels, as the benchmark runs: wall time and peak memory of one batch of five.
#    Compare group.wall_seconds with the sum of five sequential trials; peak_cuda_allocated is in the JSON.
$P -B $S/equiv_driver.py $FULL --no-states --mode sequential --seeds $SEEDS --out $S/traces/gpu-default-seq.npz
$P -B $S/equiv_driver.py $FULL --no-states --mode joint --seeds $SEEDS --out $S/traces/gpu-default-joint.npz

# 4. Fifteen trials (three mixtures of the 65536-sample bucket x five seeds): expected peak allocation about 13.5 GiB.
D=$(dirname $(dirname $M))
$P -B $S/equiv_driver.py --device cuda --threads 1 --mixture $D/0001/mix.flac $D/0002/mix.flac $D/0003/mix.flac --frames 0 \
  --steps 400 --initialized-filter-step 100 --ref-loss-max-step 200 --no-states --mode joint \
  --seeds 200400005 200400006 200400007 200400008 200400009 200400010 200400011 200400012 200400013 200400014 200400015 200400016 200400017 200400018 200400019 \
  --observation-of-trial 0 0 0 0 0 1 1 1 1 1 2 2 2 2 2 --out $S/traces/gpu-default-joint15.npz
