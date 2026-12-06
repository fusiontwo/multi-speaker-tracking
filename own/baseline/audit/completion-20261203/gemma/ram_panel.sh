#!/bin/bash
# Bind only the small audit outputs and transient caches to RAM. Keep weights on the host.
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/gemma
stage=${1:?private tmpfs directory}
[[ $(stat -f -c %T "$stage") == tmpfs && -O "$stage" && $(stat -c %a "$stage") == 700 ]]
primary=phasecoder-held-g3-after-fixed4-1203
while [[ ! -s "$base/audit/completion-20261203/spatex/paired-ram-verified.json" ]] ||
      ! awk '/MemAvailable/{exit !($2>=20*1024*1024)}' /proc/meminfo; do
    [[ $(systemctl --user show "$primary" -p FreezerState --value) == frozen ]] || exit 0
    sleep 15
done
[[ $(systemctl --user show "$primary" -p FreezerState --value) == frozen ]] || exit 0
[[ ! -s "$src/g3-verdict.json" ]] || exit 0
mkdir -p "$stage/view" "$stage/temp"
cp -an "$src/." "$stage/view/"
opts=(--die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp
      --bind "$stage/view" "$src" --bind "$stage/temp" /tmp/gemma-cache --chdir "$base")
export TMPDIR=/tmp/gemma-cache XDG_CACHE_HOME=/tmp/gemma-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bwrap "${opts[@]}" "$base/.artifacts/env/dixtral-gpu/bin/python" -IB "$src/g3_eval.py" --held-stage
# The native publisher waits for the ordinary held job. Here the same completed scorer
# has just returned while that job is still frozen. Use the registered pair comparisons.
bwrap "${opts[@]}" "$base/.artifacts/env/data/bin/python" -IB "$src/paired_verdict.py" --completed-panel
/usr/bin/python3 -IB "$src/commit_ram_panel.py"
