#!/usr/bin/env bash
# Evaluate the merged checkpoint with the author's ASR or question-answering configuration.
set -euo pipefail
# A long inference must finish against the shell program it started with.
if [[ ${1-} != --loaded-benchmark-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-benchmark-script "$@"
fi
shift
base=$(cd "$(dirname "$0")/.." && pwd)
r=$(realpath "$base/.artifacts")
cutset=$(realpath "${1:?Lhotse evaluation cutset}")
out=$(realpath -m "${2:?new native output directory}")
mode=${3:-asr}
case "$mode" in
    asr|asr-mask-history-control) decode_options=(+decode=qa_ft) ;;
    qa) decode_options=(+decode_qa=qa_ft training.use_lora=false) ;; # The release weights already contain the adapters.
    qa-single-control) decode_options=(+decode_qa=qa_ft training.use_lora=false training.per_device_eval_batch_size=1) ;;
    *) exit 2 ;;
esac
py=${DIXTRAL_PYTHON:-"$r/env/dixtral-gpu/bin/python"}
if [[ ${DIXTRAL_DECODER_PLACEMENT:-} == staged && -z ${DIXTRAL_AUDIO_CACHE+x} && "$mode" == qa &&
      "$py" == "$r/env/dixtral-gpu/bin/python" && "$out" == "$r"/outputs/dixtral-native-qa/group-* &&
      -f "$base/evidence/inputs/dixtral-acoustic-cache-reuse.json" ]]; then
    "$py" "$base/tools/verify_dixtral_acoustic_cache.py" check-staged
    export DIXTRAL_AUDIO_CACHE=reuse
fi
source_dir="$r/src/dixtral"
export MANIFEST_DIR="$r/data/manifests" MUSAN_ROOT="$r/data" EXPERIMENT_PATH="$out"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1
mkdir -p "$out"
cpu_options=()
if [[ "${CUDA_VISIBLE_DEVICES-available}" == "" ]]; then
    cpu_options+=(+training.use_cpu=true)
fi
if [[ ${#cpu_options[@]} -gt 0 || "$mode" == asr-mask-history-control ]]; then
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    cp -R "$source_dir/src" "$source_dir/configs" "$work/"
    if [[ ${#cpu_options[@]} -gt 0 ]]; then
        patch --silent -p1 -d "$work" < "$base/patches/dixtral-cpu-stno-precision.patch"
        if [[ ${DIXTRAL_CPU_LOAD_BF16_CONTROL:-0} == 1 ]]; then
            [[ "$mode" == asr || "$mode" == asr-mask-history-control ]]
            patch --silent -p1 -d "$work" < "$base/patches/dixtral-cpu-eval-load.patch"
        fi
    fi
    if [[ "$mode" == asr-mask-history-control ]]; then
        patch --silent -p1 -d "$work" < "$base/patches/dixtral-checkpoint-era-input-mask.patch"
    fi
    source_dir="$work"
fi
export PYTHONPATH="$source_dir:$source_dir/src"
"$py" - "$base" "$cutset" "$out" "$source_dir" "$mode" <<'PYTHON'
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

import torch

base, cutset, out, source = map(Path, sys.argv[1:5])
repo = (base/'.artifacts/src/dixtral').resolve()
code = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert code == json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit']
subprocess.run(['git','-C',str(repo),'diff','--quiet','HEAD','--','src','configs'],check=True)
historical_mask = sys.argv[5]=='asr-mask-history-control'
assert (source != repo) == (not torch.cuda.is_available() or historical_mask)
state = dict(python=sys.executable, code=code, source_modified=source != repo,
             device='cuda' if torch.cuda.is_available() else 'cpu',
             inputs=hashlib.sha256(cutset.read_bytes()).hexdigest(),
             checkpoint=json.loads((base/'locks/hub.json').read_bytes())['dixtral']['revision'],
             wave_or_mask_transform_sha256=hashlib.sha256((source/'src/models/dicow/FDDT.py').read_bytes()).hexdigest(),
             packages={k:version(k) for k in ['torch','torchaudio','transformers','lhotse','meeteval']})
if state['device']=='cuda' and state['packages']['torch']=='2.10.0+cu128':
    work=Path(sys.prefix).parent
    lock=base/'locks/dixtral-torch210-cuda.json'
    wheels=json.loads(lock.read_bytes())['wheels']
    assert all(json.loads((work/(key+'-installed.json')).read_bytes())==row for key,row in wheels.items())
    install=json.loads((work/'runtime.json').read_bytes())
    assert install['torch']==install['torchaudio']==state['packages']['torchaudio']=='2.10.0+cu128'
    state['wheel_lock_sha256']=hashlib.sha256(lock.read_bytes()).hexdigest()
    state['installation']=install
if os.environ.get('DIXTRAL_CPU_LOAD_BF16_CONTROL')=='1':
    import struct
    assert state['device']=='cpu' and sys.argv[5] in ('asr','asr-mask-history-control')
    counts=0
    for shard in (base/'.artifacts/models/dixtral').glob('*.safetensors'):
        with shard.open('rb') as stream:
            header=json.loads(stream.read(struct.unpack('<Q',stream.read(8))[0]))
        tensors=[v for k,v in header.items() if k!='__metadata__']
        assert all(v['dtype']=='BF16' for v in tensors)
        counts+=len(tensors)
    assert counts==1026
    state['cpu_load_control']=dict(checkpoint_bf16_tensors=counts,
        container_sha256=hashlib.sha256((source/'src/models/container.py').read_bytes()).hexdigest())
if historical_mask:
    import ast
    path='src/data/local_datasets.py'
    previous='874450d02a3f35351755179f3da5e243694221a7'
    old=subprocess.check_output(['git','-C',str(repo),'show',previous+':'+path])
    def method(data):
        node,=[n for n in ast.walk(ast.parse(data)) if isinstance(n,ast.FunctionDef) and n.name=='get_stno_mask']
        return ast.dump(node,include_attributes=False)
    effective=(source/path).read_bytes()
    assert method(effective)==method(old) and method(effective)!=method((repo/path).read_bytes())
    state['diagnostic_mask_source']=dict(commit=previous,patched_loader_sha256=hashlib.sha256(effective).hexdigest(),
          patch_sha256=hashlib.sha256((base/'patches/dixtral-checkpoint-era-input-mask.patch').read_bytes()).hexdigest())
if sys.argv[5] in ('qa','qa-single-control'):
    state['configuration'] = 'decode_qa/qa_ft'
if os.environ.get('DIXTRAL_DECODER_PLACEMENT'):
    state['decoder_placement'] = os.environ['DIXTRAL_DECODER_PLACEMENT']
    state['placement_implementation_sha256'] = hashlib.sha256((base/'recipes/dixtral_decoder_offload.py').read_bytes()).hexdigest()
if os.environ.get('DIXTRAL_AUDIO_LAYER_STAGING'):
    assert not os.environ.get('DIXTRAL_DECODER_PLACEMENT') and sys.argv[5] == 'qa'
    state['audio_block_placement_sha256'] = hashlib.sha256((base/'recipes/dixtral_stage_audio_blocks.py').read_bytes()).hexdigest()
if os.environ.get('DIXTRAL_TRACE_SUMMARY_ATTENTION') == '1':
    assert sys.argv[5] == 'qa'
    state['attention_observer_sha256'] = hashlib.sha256((base/'recipes/dixtral_trace_summary_attention.py').read_bytes()).hexdigest()
if os.environ.get('DIXTRAL_AUDIO_CACHE'):
    state['acoustic_cache'] = os.environ['DIXTRAL_AUDIO_CACHE']
    state['acoustic_cache_sha256'] = hashlib.sha256((base/'recipes/dixtral_acoustic_cache.py').read_bytes()).hexdigest()
if sys.argv[5] == 'qa-single-control':
    state['diagnostic_batch_size'] = 1
(out/'runtime.json').write_text(json.dumps(state,indent=2)+'\n')
PYTHON
runner=("$py")
if [[ ${DIXTRAL_TRACE_ASR_TOKENS:-0} == 1 ]]; then
    [[ "$mode" == asr ]]
    runner+=("$base/recipes/dixtral_trace_asr_tokens.py")
fi
if [[ ${DIXTRAL_TRACE_SUMMARY_ATTENTION:-0} == 1 ]]; then
    [[ "$mode" == qa ]]
    runner+=("$base/recipes/dixtral_trace_summary_attention.py")
fi
if [[ -n "${DIXTRAL_AUDIO_CACHE:-}" ]]; then
    [[ "$mode" == qa && ( "$DIXTRAL_AUDIO_CACHE" == verify || "$DIXTRAL_AUDIO_CACHE" == reuse ) ]]
    runner+=("$base/recipes/dixtral_acoustic_cache.py")
fi
if [[ -n "${DIXTRAL_AUDIO_LAYER_STAGING:-}" ]]; then
    [[ "$DIXTRAL_AUDIO_LAYER_STAGING" == 1 && "$mode" == qa && -z "${DIXTRAL_DECODER_PLACEMENT:-}" && -z "${DIXTRAL_CUDA_MEMORY_FRACTION:-}" ]]
    runner+=("$base/recipes/dixtral_stage_audio_blocks.py")
fi
if [[ -n "${DIXTRAL_DECODER_PLACEMENT:-}" ]]; then
    [[ "$mode" == qa && -n "${DIXTRAL_CUDA_MEMORY_FRACTION:-}" ]]
    runner+=("$base/recipes/dixtral_decoder_offload.py")
elif [[ -n "${DIXTRAL_CUDA_MEMORY_FRACTION:-}" ]]; then
    export REPRO_CUDA_MEMORY_FRACTION="$DIXTRAL_CUDA_MEMORY_FRACTION"
    runner+=("$base/recipes/dicow_bounded_gpu.py")
fi
python3 "$base/recipes/scheduled_gpu.py" "${runner[@]}" "$source_dir/src/main.py" "${decode_options[@]}" \
    "model.dixtral_base_model=$r/models/dixtral" model.dixtral_load_fddt_from=null \
    +model.skip_reinit=true "data.dev_cutsets=[$cutset]" "data.eval_cutsets=[$cutset]" \
    training.save_visualizations=false '+training.report_to=[]' "${cpu_options[@]}" "training.output_dir=$out/decode" "hydra.run.dir=$out/hydra"
