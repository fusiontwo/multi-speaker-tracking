#!/usr/bin/env bash
# Release the GPU after separation. The author BLSTM/Kaldi recognizer runs on the CPU.
set -euo pipefail
stage=${1:?separate or decode}
milestone=${2:?training milestone}
staging=${3:?stream directory}
dest=${4:?per-batch outputs}
score=${5:?full-set output}
case "$stage" in
  separate) admit=(--gpu) ;;
  decode) admit=() ;;
  *) exit 2 ;;
esac
mkdir -p "$staging" "$dest"
for ((batch=0;batch<40;batch++)); do
    stem=$(printf '%04d' "$((batch*112))")
    if [[ $stage == decode ]]; then
        while [[ ! -f $staging/$stem/manifest.json && ! -f $dest/$stem.json ]]; do sleep 5; done
    fi
    bash scripts/run_rebuild_guarded.sh "${admit[@]}" env \
        PYTHONPATH=.runtime/spatialnet_dependencies TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
        .venv-gpu/bin/python -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("experiments.independent_spatial_replay",run_name="__main__")' \
        --stage "$stage" --staging "$staging" --first-batch "$batch" --stop-batch "$((batch+1))" \
        --milestone "$milestone" --output "$dest"
done
if [[ $stage == decode ]]; then
    grid=results/metrics/libricss_original_asr_test
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m evaluation.rebuild.spatialnet_conditions \
        "$grid/inputs.jsonl" "$grid/predictions.jsonl" "$dest" "$dest/manifest.json" "$score" --milestone "$milestone"
fi
