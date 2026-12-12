"""Invoke the release card's NeMo evaluation program on raw AMI audio."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('channel',choices=['smoke','pair','sdm','ihm','ali-far','ali-near','nsf-sc','nsf-mhm','dihard3-sample'])
parser.add_argument('output',type=Path)
parser.add_argument('--latency', choices=['30.4','1.04','0.64','0.32'],default='30.4')
parser.add_argument('--feature-budget',type=float,help='duration bound for the official memory-safe frontend. The upstream default is 36000 s')
parser.add_argument('--cuda-memory-fraction',type=float,help='Limit the CUDA allocator when sharing the GPU with another raw run.')
args = parser.parse_args()
if args.cuda_memory_fraction is not None and not 0 < args.cuda_memory_fraction <= 1:
    parser.error('--cuda-memory-fraction must be positive and at most one')
root = (Path(__file__).resolve().parents[1]/'.artifacts').resolve()
args.output = args.output.resolve()
args.output.mkdir(parents=True,exist_ok=False)
if args.channel == 'dihard3-sample':
    import hashlib
    selected = json.loads((root/'data/diarization-benchmarks/dihard3-sample/manifest.json').read_text())
    row, = selected
    assert row['uid'] == 'DH_EVAL_0002'
    for field, hash_field in [('file','sha256'),('ref','reference_sha256')]:
        assert hashlib.sha256(Path(row[field]).read_bytes()).hexdigest() == row[hash_field]
elif args.channel.startswith(('ali-','nsf-')):
    manifest_name = {'nsf-mhm':'mhm.json','ali-near':'ali-mhm.json'}.get(args.channel,'manifest.json')
    rows = json.loads((root/'data/nemotron-eval'/manifest_name).read_text())
    selected = [r for r in rows if r['condition']==args.channel]
    assert len(selected)==(160 if args.channel.startswith('nsf-') else 20)
else:
    rows = json.loads((root/'data/ami/manifest.json').read_text())
    selected = [r for r in rows if r['channel']==('sdm' if args.channel in ('smoke','pair') else args.channel)]
    assert len(selected)==16 and len({r['session'] for r in selected})==16
if args.channel=='smoke':
    selected=selected[:1]
elif args.channel=='pair':
    selected=selected[:2]
manifest = args.output/'audio.jsonl'
with manifest.open('w') as f:
    for row in selected:
        uri=row['session']
        # NeMo matches the RTTM URI to the basename of the recording.
        source = root/'data/ami'/row['file']
        wav = args.output/(uri+source.suffix)
        wav.symlink_to(source)
        ref=Path(row['ref']) if 'ref' in row else root/'src/forced/AMI/test'/(uri+'.rttm')
        assert ref.is_file()
        f.write(json.dumps(dict(audio_filepath=str(wav),offset=0,
            duration=min(30,row['frames']/16000) if args.channel in ('smoke','pair') else row['frames']/16000,
            rttm_filepath=str(ref),text='-',label='infer'))+'\n')
fifo,chunk,right,update={'30.4':(40,340,40,300),'1.04':(264,9,4,222),'0.64':(264,6,2,222),'0.32':(264,3,1,222)}[args.latency]
feature_budget=args.feature_budget if args.feature_budget is not None else (30 if args.channel=='pair' else 3000)
script=root/'src/nemotron/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py'
cmd=[sys.executable,str(script),'model_path='+str(root/'models/nemotron/Nemotron-3-Diarization.nemo'),
     'dataset_manifest='+str(manifest),'batch_size=32','collar=0','ignore_overlap=false','precision=bf16',
     'compile_encoder=false',f'max_batch_dur={feature_budget}','chunk_left_context=0','spkcache_len=264',f'chunk_len={chunk}',f'chunk_right_context={right}',
     f'fifo_len={fifo}',f'spkcache_update_period={update}','out_rttm_dir='+str(args.output/'rttm'),
     'out_preds_tensors='+str(args.output/'predictions.pt')]
(args.output/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
if args.cuda_memory_fraction is None:
    subprocess.run([sys.executable,Path(__file__).with_name('scheduled_gpu.py').resolve(),*cmd],cwd=args.output,check=True)
else:
    import torch

    launcher = list(sys.argv)
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    torch.cuda.reset_peak_memory_stats()
    os.chdir(args.output)
    sys.path.insert(0,str(script.parent))
    sys.argv = cmd[1:]
    try:
        runpy.run_path(str(script),run_name='__main__')
    finally:
        info = dict(launcher=launcher,python=sys.executable,allocator_fraction=args.cuda_memory_fraction,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (args.output/'cuda-memory.json').write_text(json.dumps(info,indent=2)+'\n')
