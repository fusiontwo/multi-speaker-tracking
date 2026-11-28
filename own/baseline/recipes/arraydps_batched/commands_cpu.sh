#!/bin/bash
# CPU runs behind the trial-batching feasibility report (2026-11-28).  Each line was run on its own, one at a time.
# Reduced arguments: 16000 leading frames (2 s, padded to 16384), --steps 16 instead of 400,
# initialized_filter_step 4 instead of 100, ref_loss_max_step 8 instead of 200 (same 1/4 and 1/2 of the schedule).
# Everything else is what recipes/arraydps_spatial.build_sampler sets.  The churn per step follows from the
# official formula min(S_churn / N, sqrt(2) - 1): 0.4142 at 16 steps (0.075 at 400).
# OMP_WAIT_POLICY=PASSIVE only stops idle OpenMP threads from spinning on the shared cores (a score took
# 10-12 s instead of 1.7-2.1 s without it); it does not change the thread count or the arithmetic.
set -euo pipefail
S=/tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/ca4196ac-e927-49b9-ac9f-e15e83153aad/scratchpad/arraydps
P=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/env/arraydps-gpu/bin/python
D=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/data/arraydps/merl-2mix-test
SEEDS="200400000 200400001 200400002 200400003 200400004"     # Table 2, mixture 0000, trials 0-4 of the primary run
R="--steps 16 --initialized-filter-step 4 --ref-loss-max-step 8"
run() { CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE taskset -c 0-3 "$P" -B "$S/equiv_driver.py" "$@"; }
cmp() { "$P" -B "$S/compare.py" "$@"; }

# --- benchmark sampler (.artifacts/src/arraydps-equations), 4 threads
run --mode sequential --threads 4 $R --seeds $SEEDS --out $S/traces/eq-4t-seq.npz            # (a) five official trials
run --mode joint      --threads 4 $R --seeds $SEEDS --out $S/traces/eq-4t-joint.npz          # (b) one batch of five
run --mode split      --threads 4 $R --seeds $SEEDS --out $S/traces/eq-4t-split.npz          # batched driver, per-trial kernels
run --mode sequential --threads 4 $R --seeds 200400000 --out $S/traces/eq-4t-seq-repeat-200400000.npz   # self-repeat
run --mode sequential --threads 4 $R --seeds 200400004 --out $S/traces/eq-4t-seq-repeat-200400004.npz
cmp $S/traces/eq-4t-seq.npz $S/traces/eq-4t-joint.npz --steps --json $S/traces/cmp-eq-4t-seq-vs-joint.json
cmp $S/traces/eq-4t-seq.npz $S/traces/eq-4t-split.npz --json $S/traces/cmp-eq-4t-seq-vs-split.json
cmp $S/traces/eq-4t-seq.npz $S/traces/eq-4t-seq-repeat-200400000.npz,$S/traces/eq-4t-seq-repeat-200400004.npz --json $S/traces/cmp-eq-4t-seq-vs-repeat.json

# --- same, 1 thread
run --mode sequential --threads 1 $R --seeds 200400000 200400001 200400002 --out $S/traces/eq-1t-seq-a.npz
run --mode sequential --threads 1 $R --seeds 200400003 200400004 --out $S/traces/eq-1t-seq-b.npz
run --mode joint      --threads 1 $R --seeds $SEEDS --out $S/traces/eq-1t-joint.npz
cmp $S/traces/eq-1t-seq-a.npz,$S/traces/eq-1t-seq-b.npz $S/traces/eq-1t-joint.npz --json $S/traces/cmp-eq-1t-seq-vs-joint.json
cmp $S/traces/eq-4t-seq.npz $S/traces/eq-1t-seq-a.npz,$S/traces/eq-1t-seq-b.npz --json $S/traces/cmp-eq-seq-4t-vs-1t.json   # official code, 4 vs 1 thread

# --- which kernel depends on the batch size at 4 threads
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE taskset -c 0-3 $P -B $S/audit_kernels.py $S/traces/eq-4t-seq.npz --step 0 --threads 4 --json $S/traces/audit-4t-step0.json

# --- two mixtures of different true length (16000 and 14000 frames, both padded to 16384) in one batch
run --mode sequential --threads 4 $R --mixture $D/0000/mix.flac $D/0001/mix.flac --frames 16000 14000 --seeds 200400000 200400005 200400006 200400001 --observation-of-trial 0 1 1 0 --out $S/traces/eq-4t-2mix-seq.npz
run --mode joint      --threads 4 $R --mixture $D/0000/mix.flac $D/0001/mix.flac --frames 16000 14000 --seeds 200400000 200400005 200400006 200400001 --observation-of-trial 0 1 1 0 --out $S/traces/eq-4t-2mix-joint.npz
cmp $S/traces/eq-4t-2mix-seq.npz $S/traces/eq-4t-2mix-joint.npz --json $S/traces/cmp-eq-4t-2mix-seq-vs-joint.json

# --- official release 750ac2b with its README settings (.artifacts/src/arraydps-paper: SNR-gated reference loss), 1 thread
run --variant release-readme --mode sequential --threads 1 $R --seeds 200400000 200400001 200400002 --out $S/traces/rel-1t-seq-a.npz
run --variant release-readme --mode joint      --threads 1 $R --seeds 200400000 200400001 200400002 --out $S/traces/rel-1t-joint.npz
cmp $S/traces/rel-1t-seq-a.npz $S/traces/rel-1t-joint.npz --json $S/traces/cmp-rel-1t-seq-vs-joint.json
# the official 20 dB gate never separates the trials in 16 steps; -5 dB makes one score call use the reference loss for one trial only
run --variant release-readme --ref-loss-snr-threshold -5 --mode sequential --threads 1 $R --seeds 200400000 200400001 200400002 --out $S/traces/rel-gate-1t-seq.npz
run --variant release-readme --ref-loss-snr-threshold -5 --mode joint      --threads 1 $R --seeds 200400000 200400001 200400002 --out $S/traces/rel-gate-1t-joint.npz
cmp $S/traces/rel-gate-1t-seq.npz $S/traces/rel-gate-1t-joint.npz --json $S/traces/cmp-rel-gate-1t-seq-vs-joint.json

# --- timing repeat of (a) and (b), back to back
run --mode sequential --threads 4 $R --seeds $SEEDS --out $S/traces/eq-4t-seq-timing2.npz
run --mode joint      --threads 4 $R --seeds $SEEDS --out $S/traces/eq-4t-joint-timing2.npz
cmp $S/traces/eq-4t-seq.npz $S/traces/eq-4t-seq-timing2.npz
cmp $S/traces/eq-4t-joint.npz $S/traces/eq-4t-joint-timing2.npz

# --- full mixture 0000 (35269 frames, padded to 65536), three steps that pass through all three guidance phases, two trials
run --mode sequential --threads 4 --frames 0 --steps 3 --initialized-filter-step 1 --ref-loss-max-step 2 --seeds 200400000 200400001 --out $S/traces/full-4t-sequential.npz
run --mode joint      --threads 4 --frames 0 --steps 3 --initialized-filter-step 1 --ref-loss-max-step 2 --seeds 200400000 200400001 --out $S/traces/full-4t-joint.npz
cmp $S/traces/full-4t-sequential.npz $S/traces/full-4t-joint.npz --json $S/traces/cmp-full-4t-seq-vs-joint.json

# --- the wait policy does not change results (three steps, one trial, with and without OMP_WAIT_POLICY)
run --mode sequential --threads 4 --steps 3 --initialized-filter-step 1 --ref-loss-max-step 2 --seeds 200400000 200400001 --out $S/traces/tiny-4t-sequential.npz
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 taskset -c 0-3 $P -B $S/equiv_driver.py --mode sequential --threads 4 --steps 3 --initialized-filter-step 1 --ref-loss-max-step 2 --seeds 200400000 --out $S/traces/tiny-4t-sequential-default-wait.npz
cmp $S/traces/tiny-4t-sequential.npz $S/traces/tiny-4t-sequential-default-wait.npz --json $S/traces/cmp-tiny-4t-passive-vs-default-wait.json

# --- elementwise SiLU alone: batch of five versus one trial at a time (no model)
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 $P -B $S/probe_silu_chunks.py 4
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE taskset -c 4-7 $P -B $S/probe_silu_chunks.py 1

# Kept traces: eq-4t-seq.npz and eq-4t-joint-timing2.npz (the pair behind cmp-eq-4t-seq-vs-joint.json/.txt).
# The other .npz files were removed to save disk; every run report (.json) and comparison (cmp-*.json) is kept.
