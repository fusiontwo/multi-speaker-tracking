#!/usr/bin/env bash
# Run from own/baseline with a licensed corpus root and a new private results directory.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'Usage: run_licensed_split.sh dihard3|callhome2 CORPUS_ROOT PINNED_GIT_CHECKOUT NEW_PRIVATE_OUTPUT' >&2
    exit 2
fi
umask 077
base=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$base"
corpus=$(realpath -e "$2")
checkout=$(realpath -e "$3")
output=$(realpath -m "$4")
rev=ca3f93a516ff172e32951928aea6f96a977a7600
case "$1" in
    dihard3) manifest=dihard3_eval.json ;;
    callhome2) manifest=callhome_part2_eval.json ;;
    *) exit 2 ;;
esac
[[ -d "$corpus" && "$(git -C "$checkout" rev-parse HEAD)" == "$rev" ]]
git -C "$checkout" diff --quiet HEAD -- nemo examples
py="$base/.artifacts/env/nemotron-official-cu13/bin/python"
nm="$base/local/by_model/nemotron"
export PYTHONPATH="$checkout:$base/.artifacts/tools/nemo-ivan-logger"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir "$output"
"$py" -B "$nm/nemo_author_manifest.py" "$1" "audit/ivan-20261212/manifests/$manifest" "$corpus" "$output/manifest"
if [[ ! -s "$output/manifest/audio.jsonl" ]]; then
    echo "Incomplete split. See $output/manifest/coverage.json" >&2
    exit 1
fi
for latency in 30.4 1.04 0.64 0.32; do
    "$py" -B "$nm/nemo_licensed.py" "$1" "$output/manifest/audio.jsonl" --checkout "$checkout" \
        --latency "$latency" --output "$output/$latency"
done
