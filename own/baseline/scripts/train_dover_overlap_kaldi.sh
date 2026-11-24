#!/usr/bin/env bash
# Run the author's 40-epoch trainer in resumable native iteration groups on the shared GPU.
set -euo pipefail
recipe=$(realpath "${1:?Original Kaldi AMI recipe}")
work=$(realpath "${2:?Prepared feature and target workspace}")
kaldi=$(realpath "${3:?CUDA Kaldi prefix}")
legacy=$(realpath "${4:?Python 3.8 NumPy 1.23 prefix}")
proof=$(realpath -m "${5:?Full train feature receipt}")
guard=$(realpath scripts/run_rebuild_guarded.sh)
while [[ ! -s "$proof" ]]; do sleep 30; done
"$kaldi/bin/cuda-compiled"
for part in steps utils conf; do
    if [[ ! -e "$work/$part" ]]; then ln -s "$recipe/$part" "$work/$part"; fi
done
export LC_ALL=C
export PATH="$work/utils:$work/utils/parallel:$kaldi/bin:$legacy/bin:$PATH"
cat >"$work/path.sh" <<EOF
export LC_ALL=C
export PATH=$(printf '%q' "$PATH")
EOF
cat >"$work/cmd.sh" <<'EOF'
export train_cmd="run.pl --max-jobs-run 1"
export decode_cmd="run.pl --max-jobs-run 1"
EOF
# The only recipe edit exposes train_raw_rnn's own stop-before-iteration flag.
python3 - "$recipe" "$work" <<'PY'
from pathlib import Path
import sys
recipe, work = map(Path, sys.argv[1:])
src = (recipe/"local/overlap/run_tdnn_lstm.sh").read_text()
needle = "steps/nnet3/train_raw_rnn.py --stage=$train_stage"
if src.count(needle) != 1:
    raise ValueError("Unrecognized native training driver")
(work/"run_iteration.sh").write_text(src.replace(needle,needle+" --exit-stage=$DOVER_EXIT_STAGE"))
PY
network="$work/exp/overlap_1a/tdnn_lstm_1a"
while [[ ! -s "$network/final.raw" ]]; do
    start=-10
    outer=1
    stop=0
    if [[ -d "$network" ]]; then
        current=$(find "$network" -maxdepth 1 -name '*.raw' -printf '%f\n' | sed -n 's/^\([0-9][0-9]*\)\.raw$/\1/p' | sort -n | tail -1)
        if [[ -n "$current" ]]; then
            start=$current
            outer=2
            stop=$((current+1))
        fi
    fi
    budget=()
    if (( start >= 0 )); then budget=(--gpu); fi
    bash "$guard" "${budget[@]}" env "DOVER_EXIT_STAGE=$stop" "PATH=$PATH" bash -c '
        set -eu
        cd "$1"
        bash run_iteration.sh --stage "$2" --train-stage "$3" --nj 2 --data-dir data/train_ovl_whole --targets-dir exp/overlap_1a --dir exp/overlap_1a/tdnn_lstm
    ' kaldi "$work" "$outer" "$start" >"$work/train_${start}.log" 2>&1
    if [[ ! -s "$network/$stop.raw" && ! -s "$network/final.raw" ]]; then
        echo "Native iteration $start ended without its expected checkpoint" >&2
        exit 1
    fi
done
sha256sum "$network/final.raw" "$network/post_output.vec"
