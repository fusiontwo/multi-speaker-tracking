#!/usr/bin/env bash
set -euo pipefail
model=${1:?supply model key}
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "${ARTIFACT_ROOT:-$base/.artifacts}")
uv=${UV:-$root/tools/bin/uv}
envdir=$root/env/${2:-$model}
case "$model" in
    spatex|arraydps) py=3.8 ;;
    diarizen|lseend) py=3.10 ;;
    phasecoder|community|nemotron|moss) py=3.12 ;;
    dicow|dixtral) py=3.11 ;;
    *) exit 2 ;;
esac
"$uv" venv --allow-existing --python "$py" "$envdir"
export UV_LINK_MODE=hardlink
install() { "$uv" pip install --python "$envdir/bin/python" "$@"; }
cpu=https://download.pytorch.org/whl/cpu
gpu=https://download.pytorch.org/whl/cu128
case "$model" in
    phasecoder) install "jax[cpu]" -r "$root/src/phasecoder/requirements.txt" ;;
    spatex)
        install torch==2.4.1 torchaudio==2.4.1 --index-url "$cpu"
        install -r "$root/src/spatex/requirements.txt"
        install --no-deps "$root/src/spatex" ;;
    lseend)
        install torch==1.13.0 torchaudio==0.13.0 --index-url "$cpu"
        install 'setuptools<81' hyperpyyaml 'librosa==0.9.2' 'numpy==1.23.5' 'scipy<1.13' soundfile h5py 'einops<0.9' 'pyannote.metrics==3.2.1' 'pyannote.core==5.0.0' 'pyannote.database==5.1.3' kaldiio ;;
    diarizen)
        install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url "$cpu"
        install 'setuptools<81' wheel flit_core
        install --no-build-isolation "$root/src/diarizen/pyannote-audio" "$root/src/diarizen" -c "$root/src/diarizen/constraints.txt" 'lightning==2.2.5' 'torchmetrics==1.4.3' 'speechbrain==1.0.3' 'huggingface-hub<1' toml h5py torchinfo thop pandas openpyxl 'accelerate==1.6.0' psutil -r "$root/src/diarizen/dscore/requirements.txt" ;;
    community|moss|nemotron)
        install torch==2.8.0 torchaudio==2.8.0 --index-url https://pypi.org/simple
        case "$model" in
            community) install "$root/src/community[cli]" typer==0.15.1 shellingham==1.5.4 'torchcodec==0.7.0' 'torch==2.8.0' 'torchaudio==2.8.0'  ;;
            moss) install "$root/src/moss" 'rapidfuzz==2.13.7' ;;
            nemotron) install "$root/src/nemotron[asr]" 'torch==2.8.0' 'torchaudio==2.8.0' pyannote.metrics pyannote.database ;;
        esac ;;
    arraydps)
        install 'torch==1.11.0+cu113' 'torchaudio==0.11.0+cu113' --index-url https://download.pytorch.org/whl/cu113
        install -r "$root/src/arraydps/requirements.txt" ;;
    dixtral|dicow)
        if [[ "$model" == dicow ]]; then tv=2.5.1; else tv=2.10.0; fi
        install "torch==$tv" "torchaudio==$tv" --index-url "$cpu"
        if [[ "$model" == dicow ]]; then
            install 'setuptools<81' wheel flit_core
            # The editable URL points outside the remote tree. Its pinned revision is the bundled submodule.
            git -C "$root/src/dicow/DiariZen" rev-parse HEAD | grep -qx 4d1009d4a3f1bc41777623e9d74b8081564cddf9
            sed '/^-e git+/d; /^nvidia-/d; /^triton==/d' "$root/src/dicow/requirements.txt" > "$root/logs/dicow-cpu-requirements.txt"
            install --no-build-isolation "$root/src/dicow/DiariZen/pyannote-audio" "$root/src/dicow/DiariZen" -r "$root/logs/dicow-cpu-requirements.txt"
        else
            install -r "$root/src/$model/requirements.txt" rouge-score==0.1.2
        fi ;;
esac
"$uv" pip freeze --python "$envdir/bin/python" > "$root/logs/$(basename "$envdir").freeze"
