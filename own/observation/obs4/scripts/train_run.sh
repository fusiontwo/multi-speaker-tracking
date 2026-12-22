#!/bin/bash
# Isolate derived targets, optimization and all logs from the archived system.
set -eu
cd "$(dirname "$0")/.."
base=$PWD
export THREADS=${THREADS:-1}
source env.sh
run=${1:-replica}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
target="$base/experiments/$run"
mkdir -p "$target"/{configs,logs,checkpoints,results/raw}
cd "$target"
if [[ ! -e data ]]; then ln -s "$base/data" data; fi
for f in "$base"/results/raw/{ac_,audio_,array_,choices_,maps_,pc_}*.npz;do
 if [[ ! -e results/raw/${f##*/} ]];then ln -s "$f" results/raw/;fi
done
for phase in spatial features fusion counterfactual policy contrast robust;do
 args=()
 if [[ $phase = spatial ]]; then args=(cpu); fi
 python -u "$base/training/$phase.py" "${args[@]}" >>"logs/$phase.log" 2>&1
done
