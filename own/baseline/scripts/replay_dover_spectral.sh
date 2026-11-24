#!/usr/bin/env bash
# Run the original single-label spectral stage on already verified Mix-Headset x-vectors.
set -euo pipefail
front=$(realpath "${1:?directory created by reproduce_dover_xvectors.sh}")
out=$(realpath -m "${2:?fresh result directory}")
py=$(realpath -s .venv/bin/python)
kaldi=$(realpath .kaldi/bin)
reference=$(realpath .runtime/repro16_sources/dover_paper/egs/ami/ref_rttm_test)
dscore=$(realpath vendor/dscore/score.py)
mkdir -p "$out"
cd "$front"
export PATH="$front/utils:$front/utils/parallel:$(dirname "$py"):$kaldi:$PATH" LC_ALL=C
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -s receipt.json
diarization/score_cossim.sh --cmd run.pl --nj 2 "$front/xvectors" "$front/cossim"
diarization/scluster.sh --cmd run.pl --nj 2 --rttm-channel 1 "$front/cossim" "$front/single_spectral"
cp single_spectral/rttm "$out/single_spectral.rttm"
"$py" "$dscore" -r "$reference" -s "$out/single_spectral.rttm" --collar 0 --n_digits 4 >"$out/dscore.txt"
