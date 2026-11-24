#!/usr/bin/env bash
set -euo pipefail
tag=${1:?ami-sdm, ami-mhm, nsf-sc, nsf-mhm, ali-far or ali-near}
out=${2:?new output directory}
work=${3:?extended input directory}
host=(../acoustic-spatial-linguistic*/)
weight=checkpoints/nemotron3_diarization/Nemotron-3-Diarization.nemo
case "$tag" in
    ami-sdm) count=16; mf=.runtime/repro16_ami/manifest.json; cap=2500; opts=(); presets=(1.04 0.32 0.64) ;;
    nsf-sc) count=160; mf=results/rebuild/notsofar_sc_inputs/manifest.json; cap=1000; opts=(--groups docs/rebuild/notsofar_sc_inputs.json); presets=(1.04 0.32 0.64) ;;
    ami-mhm|ali-far|ali-near|nsf-mhm)
      bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.prepare_nemo_microphones "$tag" "$work/$tag"
      mf=$work/$tag/manifest.jsonl; count=16; if [[ $tag == ali-* ]]; then count=20; fi
      cap=2500; opts=(--input-roster "$work/$tag/input_receipt.json"); presets=(30.4 1.04 0.32 0.64)
      if [[ $tag == nsf-mhm ]]; then count=80; cap=1000; presets=(30.4 1.04 0.32); fi ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
for latency in "${presets[@]}"; do
    dest="$out/${tag}_${latency}"
    if [[ ! -s $dest/author.log ]] || ! rg -q 'Exit status: 0' "$dest/author.log"; then
        if [[ -d $dest ]]; then mv "$dest" "$dest.failed-$(date +%s)"; fi
        bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.runtime/nemotron_nemo HF_HUB_OFFLINE=1 \
          "${host[0]}.venv-nemo/bin/python" -m baselines.nemotron3_diarization.evaluate_nemo vendor/nemo_speech \
          "$weight" "$mf" "$dest" --batch-size 1 --max-batch-duration "$cap" --buffer "$latency"
    fi
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m evaluation.rebuild.nemo_native_score \
      "$mf" "$dest" "$dest/score.json" --expected "$count" "${opts[@]}"
done
