#!/usr/bin/env bash
# GPU verification of trial batching for ArrayDPS (blocks 1-4 of commands_gpu.sh), one GPU lease per command.
# Traces go to /dev/shm and are removed after each comparison; the JSON summaries are kept in evidence/inputs/arraydps-batched-gpu/.
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/../.." && pwd -P)
root=$(realpath "$base/.artifacts")
P="$root/env/arraydps-gpu/bin/python"
# The driver only writes below its own folder, so a byte-identical copy of the three scripts runs from the memory disk.
D=/dev/shm/arraydps-gpu-verify-$(id -u)
T="$D/traces"
K="$base/evidence/inputs/arraydps-batched-gpu"
mkdir -p "$T" "$K"
for f in equiv_driver.py compare.py batched_sampler.py; do cp "$base/recipes/arraydps_batched/$f" "$D/$f"; cmp "$base/recipes/arraydps_batched/$f" "$D/$f"; done
M="$root/data/arraydps/merl-2mix-test/0004/mix.flac"
SEEDS="200400020 200400021 200400022 200400023 200400024"
FULL="--device cuda --threads 1 --mixture $M --frames 0 --steps 400 --initialized-filter-step 100 --ref-loss-max-step 200 --state-every 50"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
gpu() { flock "$root/large-gpu.lock" "$@"; }
keep() { for f in "$@"; do [[ -f $f ]] && cp "$f" "$K/"; done; }

echo "== block 1: deterministic kernels, joint vs sequential $(date +%T)"
CUBLAS_WORKSPACE_CONFIG=:4096:8 gpu "$P" -B "$D/equiv_driver.py" $FULL --deterministic --mode joint --seeds $SEEDS --out "$T/gpu-det-joint.npz"; echo "joint exit $?"
CUBLAS_WORKSPACE_CONFIG=:4096:8 gpu "$P" -B "$D/equiv_driver.py" $FULL --deterministic --mode sequential --seeds $SEEDS --out "$T/gpu-det-seq.npz"; echo "sequential exit $?"
"$P" -B "$D/compare.py" "$T/gpu-det-seq.npz" "$T/gpu-det-joint.npz" --steps --json "$T/cmp-gpu-det-seq-vs-joint.json"; echo "compare exit $?"
keep "$T/gpu-det-joint.json" "$T/gpu-det-seq.json" "$T/cmp-gpu-det-seq-vs-joint.json"

echo "== block 2: split mode vs sequential $(date +%T)"
CUBLAS_WORKSPACE_CONFIG=:4096:8 gpu "$P" -B "$D/equiv_driver.py" $FULL --deterministic --mode split --seeds $SEEDS --out "$T/gpu-det-split.npz"; echo "split exit $?"
"$P" -B "$D/compare.py" "$T/gpu-det-seq.npz" "$T/gpu-det-split.npz" --json "$T/cmp-gpu-det-seq-vs-split.json"; echo "compare exit $?"
keep "$T/gpu-det-split.json" "$T/cmp-gpu-det-seq-vs-split.json"
rm -f "$T"/gpu-det-*.npz

echo "== block 3: default kernels, wall time and peak memory $(date +%T)"
gpu "$P" -B "$D/equiv_driver.py" $FULL --no-states --mode sequential --seeds $SEEDS --out "$T/gpu-default-seq.npz"; echo "sequential exit $?"
gpu "$P" -B "$D/equiv_driver.py" $FULL --no-states --mode joint --seeds $SEEDS --out "$T/gpu-default-joint.npz"; echo "joint exit $?"
keep "$T/gpu-default-seq.json" "$T/gpu-default-joint.json"
rm -f "$T"/gpu-default-*.npz

echo "== block 4: fifteen trials in one batch $(date +%T)"
R=$(dirname "$(dirname "$M")")
gpu "$P" -B "$D/equiv_driver.py" --device cuda --threads 1 --mixture "$R/0001/mix.flac" "$R/0002/mix.flac" "$R/0003/mix.flac" --frames 0 \
  --steps 400 --initialized-filter-step 100 --ref-loss-max-step 200 --no-states --mode joint \
  --seeds 200400005 200400006 200400007 200400008 200400009 200400010 200400011 200400012 200400013 200400014 200400015 200400016 200400017 200400018 200400019 \
  --observation-of-trial 0 0 0 0 0 1 1 1 1 1 2 2 2 2 2 --out "$T/gpu-default-joint15.npz"; echo "joint15 exit $?"
keep "$T/gpu-default-joint15.json"
rm -rf "$D"
echo "== done $(date +%T)"
