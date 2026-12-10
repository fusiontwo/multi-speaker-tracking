#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
torch_py=../../baseline/.artifacts/env/diarizen-gpu/bin/python
jax_py=../../baseline/.artifacts/env/phasecoder-gpu/bin/python
language_py=../../proposal/llm-only/.venv/bin/python
plot_py=../../proposal/evaluation/.venv/bin/python
asr_py=../../../motivation_exp/.venv/bin/python
mkdir -p results
case "${1:-score}" in
  full)
    python fetch_model_assets.py
    python manifest.py
    python fetch_training_audio.py
    python manifest.py
    "$torch_py" controls.py
    python language.py previous
    python language.py turn_prior
    cuda_libs=$(python -c 'from pathlib import Path; print(":".join(str(p.resolve()) for p in Path("../../proposal/llm-only/.venv/lib").glob("python*/site-packages/nvidia/*/lib")))')
    LD_LIBRARY_PATH="$cuda_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$asr_py" asr.py
    if [[ -f results/qwen4b-attribution.pt ]]; then
      "$language_py" tuned_qwen.py --secondary
    else
      "$language_py" tuned_qwen.py --train --secondary
    fi
    python run_gguf.py qwen30b --cpu-experts 34 --slots 4
    python run_gguf.py qwen35b --cpu-experts 26 --slots 4
    "$torch_py" spatial.py classical
    "$torch_py" spatial.py neural
    "$torch_py" neural_readout.py
    XLA_PYTHON_CLIENT_PREALLOCATE=false "$jax_py" phase.py encode
    "$torch_py" phase.py fit
    "$torch_py" spatial_transfer.py neural
    XLA_PYTHON_CLIENT_PREALLOCATE=false "$jax_py" spatial_transfer.py phase
    "$torch_py" spatial_bands.py neural
    XLA_PYTHON_CLIENT_PREALLOCATE=false "$jax_py" spatial_bands.py phase
    "$torch_py" external_space.py neural
    XLA_PYTHON_CLIENT_PREALLOCATE=false "$jax_py" external_space.py phase
    "$torch_py" acoustic.py ecapa resnet293 wavlm eres2netv2
    "$torch_py" meeting_tracks.py
    "$torch_py" spatial_alias.py
    ;;
  score) ;;
  *) echo "Usage: bash reproduce.sh [score|full]" >&2; exit 2 ;;
esac
"$torch_py" score.py
"$torch_py" secondary_scores.py
if [[ "${1:-score}" == full ]]; then "$torch_py" spatial_alias.py --acoustic; fi
"$torch_py" mechanisms.py
"$plot_py" figures.py
"$torch_py" audit.py --final
