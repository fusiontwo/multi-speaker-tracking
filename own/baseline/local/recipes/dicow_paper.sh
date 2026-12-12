#!/usr/bin/env bash
set -euo pipefail
# A long inference must finish against the shell program it started with.
if [[ ${1-} != --loaded-benchmark-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-benchmark-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
ref=$(realpath "${1:?reference cutset}")
out=${2:?new output directory}
attempt=$(dirname "$out")
group=$(dirname "$attempt")
if [[ $(basename "$group") == group-* && -f "$(dirname "$group")/batch-order-superseded.json" ]]; then
    echo "This run was superseded by manifest-ordered speaker batches." >&2
    exit 74
fi
mkdir "$out"
out=$(realpath "$out")
python_bin=${DICOW_PYTHON:-$root/env/dicow-paper/bin/python}
config=dicow_v3_beam_joint
extra=()
if [[ $# -gt 2 ]]; then
    hyp=$(realpath "$3")
    config=dicow_v3_beam_joint_diar
    extra=("data.dev_diar_cutsets=[$hyp]" "data.eval_diar_cutsets=[$hyp]")
fi
# A resumed group retains the feature path recorded with its first raw batch.
if [[ -f "$group/speaker-batches/identity.json" ]]; then
    DICOW_CACHE_CUT_FEATURES=$(python3 - "$group/speaker-batches/identity.json" <<'RESTORE'
import json
import sys
from pathlib import Path
print(int("feature_cache_sha256" in json.loads(Path(sys.argv[1]).read_bytes())["runtime"]))
RESTORE
)
    export DICOW_CACHE_CUT_FEATURES
fi
src="$root/src/ts-asr"
if [[ ${DICOW_COMPACT_CTC:-0} == 1 ]]; then
    src="$root/src/ts-asr-compact-ctc"
fi
if [[ -z ${DICOW_CUDA_CTC+x} && ${DICOW_COMPACT_CTC:-0} == 1 && -f "$base/evidence/inputs/dicow-cuda-ctc-raw-pilots.json" && $(basename "$group") == group-* ]]; then
    DICOW_CUDA_CTC=$(python3 "$base/tools/dicow_runs.py" --select-cuda-ctc "$group")
    export DICOW_CUDA_CTC
fi
if [[ ${DICOW_CUDA_CTC:-0} == 1 ]]; then
    src="$root/src/ts-asr-cuda-ctc"
fi
# Supervisors that were already waiting on a GPU can still checkpoint their new
# canonical groups. The pilot authenticated the wrapper and its recovered tokens.
if [[ -z ${DICOW_BATCH_CHECKPOINTS+x} && $(basename "$group") == group-* && $(basename "$(dirname "$group")") == *-native && -f "$base/evidence/inputs/dicow-batch-checkpoint-pilot.json" ]]; then
    python3 - "$base" <<'VERIFY'
import hashlib
import json
from pathlib import Path
import sys
base = Path(sys.argv[1])
proof = json.loads((base / "evidence/inputs/dicow-batch-checkpoint-pilot.json").read_bytes())
assert hashlib.sha256((base / "recipes/dicow_batch_checkpoints.py").read_bytes()).hexdigest() == proof["wrapper_sha256"]
VERIFY
    export DICOW_BATCH_CHECKPOINTS="$group/speaker-batches"
fi
export PYTHONPATH="$src/src:$src"
if [[ ${DICOW_CUDA_CTC:-0} == 1 ]]; then
    export PYTHONPATH="$PYTHONPATH:$base/recipes"
fi
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$root/hub" WANDB_MODE=disabled
export MANIFEST_DIR="$root/data/manifests" MANIFEST_DIR_DIAR="$root/data/manifests-diar" EXPERIMENT_PATH="$out" MUSAN_ROOT="$root/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd "$out"
"$python_bin" - "$src" "$base" <<'PY'
import importlib.metadata as metadata
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
source, base = map(Path, sys.argv[1:])
record = {
    "python": sys.executable,
    "git": subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
    "source": str(source),
    "ctc_implementation_sha256": hashlib.sha256((source / "src/models/dicow/decoding.py").read_bytes()).hexdigest(),
    "generation_implementation_sha256": hashlib.sha256((source / "src/models/dicow/generation.py").read_bytes()).hexdigest(),
    "weights": json.loads((base / "locks/hub.json").read_text())["dicow"]["revision"],
    "runtime_packages": {k: metadata.version(k) for k in ("torch", "transformers", "lhotse")},
}
if os.environ.get("DICOW_CACHE_CUT_FEATURES") == "1":
    record["feature_cache_sha256"] = hashlib.sha256((base / "recipes/dicow_cached_eval.py").read_bytes()).hexdigest()
if os.environ.get("DICOW_CUDA_CTC") == "1":
    record["cuda_recurrence_sha256"] = hashlib.sha256((base / "recipes/dicow_ctc_recurrence.py").read_bytes()).hexdigest()
    record["triton"] = metadata.version("triton")
Path("runtime.json").write_text(json.dumps(record, indent=2) + "\n")
PY
runner=("$python_bin")
if [[ -n "${DICOW_CUDA_MEMORY_FRACTION:-}" ]]; then
    runner+=("$base/recipes/dicow_bounded_gpu.py")
fi
if [[ -n "${DICOW_BATCH_CHECKPOINTS:-}" ]]; then
    runner+=("$base/recipes/dicow_batch_checkpoints.py")
fi
if [[ ${DICOW_CACHE_CUT_FEATURES:-0} == 1 ]]; then
    runner+=("$base/recipes/dicow_cached_eval.py")
fi
python3 "$base/recipes/scheduled_gpu.py" "${runner[@]}" "$src/src/main.py" "+decode=$config" \
 "model.whisper_model=$root/models/dicow" "data.dev_cutsets=[$ref]" "data.eval_cutsets=[$ref]" \
 "training.save_visualizations=false" "training.do_train=false" "training.decode_only=true" "${extra[@]}"
