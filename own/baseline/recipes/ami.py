"""Run the released DiariZen or Community-1 pipeline and its AMI scorer."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import torch

parser = argparse.ArgumentParser()
parser.add_argument('model', choices=['community', 'diarizen', 'diarizen-v2'])
parser.add_argument('mode', choices=['smoke', 'sdm', 'ihm', 'aishell4', 'alimeeting','voxconverse','nsf','msdwild','ramc','ava'])
parser.add_argument('output', type=Path)
parser.add_argument('--diarizen-batch', type=int, help='memory-only segmentation and embedding minibatch override')
parser.add_argument('--smoke-file',type=Path)
parser.add_argument('--preload',action='store_true',help='use the Community-1 model card waveform input')
parser.add_argument('--compare-first',type=Path,help='require first preloaded recording RTTM to match the filename-based run')
parser.add_argument('--inference-only',action='store_true',help='generate DiCoW masks without assigning a standalone diarization score')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
args.output.mkdir(parents=True, exist_ok=False)
(args.output/'command.json').write_text(json.dumps([sys.executable,*sys.argv],indent=2)+'\n')
if args.model != 'community' and args.mode == 'ihm' and not args.inference_only:
    parser.error('DiariZen reports AMI-SDM')
if args.model == 'community':
    from pyannote.audio import Pipeline
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    with torch.serialization.safe_globals([Problem, Resolution, Specifications]):
        pipeline = Pipeline.from_pretrained(root / 'models/community')
    pipeline.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
else:
    from diarizen.pipelines.inference import DiariZenPipeline
    options = None
    if args.diarizen_batch is not None:
        import toml
        options = toml.load(root / 'models' / args.model / 'config.toml')
        options['inference']['args']['batch_size'] = args.diarizen_batch
    loader = nullcontext()
    if hasattr(torch.serialization,'safe_globals'):
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        loader = torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion])
    with loader:
        pipeline = DiariZenPipeline(root / 'models' / args.model,
                                    str(root / 'models/embedding/pytorch_model.bin'), config_parse=options)
records = []
if args.mode == 'smoke':
    sample=args.smoke_file or root/'src/diarizen/example/EN2002a_30s.wav'
    inputs=[(sample.stem,sample)]
elif args.mode=='voxconverse':
    corpus=root/'data/voxconverse'
    rows=json.loads((corpus/'manifest.json').read_text())
    assert len(rows)==len({r['uid'] for r in rows})==232
    inputs=[]
    for r in rows:
        path=corpus/'audio'/(r['uid']+'.flac')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['lossless_sha256']
        inputs.append((r['uid'],path))
elif args.mode in ('nsf','msdwild','ramc','ava'):
    corpus=root/'data/ava-avd/fixed-window' if args.mode=='ava' else root/'data/diarization-benchmarks'/args.mode
    rows=json.loads((corpus/'manifest.json').read_text())
    assert len(rows)==len({r['uid'] for r in rows})=={'nsf':160,'msdwild':490,'ramc':43,'ava':54}[args.mode]
    inputs=[]
    for r in rows:
        path=Path(r['file'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        inputs.append((r['uid'],path))
elif args.mode in ('aishell4','alimeeting'):
    corpus = 'AISHELL4' if args.mode=='aishell4' else 'AliMeeting'
    reference = root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'/corpus
    ids=[line.split()[0] for line in (reference/'wav.scp').read_text().splitlines()]
    assert len(set(ids))==len(ids)==20
    inputs=[]
    for uri in ids:
        if args.mode=='alimeeting':
            if not (root/'data/alimeeting/manifest.json').is_file():raise RuntimeError('unverified archive')
            path=root/'data/alimeeting/far'/(uri+'.flac')
        elif args.model=='community':
            path=root/'data/aishell4/test/wav'/(uri+'.flac')
        else:
            import numpy as np
            import soundfile as sf
            raw=root/'data/aishell4/test/wav'/(uri+'.flac')
            path=args.output/(uri+'.flac')
            sox=shutil.which('sox') or str(root/'tools/sox/usr/bin/sox')
            env=dict(os.environ)
            if sox==str(root/'tools/sox/usr/bin/sox'):
                env['LD_LIBRARY_PATH']=str(root/'tools/sox/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
            with tempfile.TemporaryDirectory() as tmp:
                original=Path(tmp)/'original.wav'
                mono=Path(tmp)/'mono.wav'
                with sf.SoundFile(raw) as src,sf.SoundFile(original,'w',16000,8,subtype='PCM_16') as out:
                    assert src.channels==8 and src.samplerate==16000 and src.subtype=='PCM_16'
                    for block in src.blocks(blocksize=65536,dtype='int16'):out.write(block)
                subprocess.run([sox,str(original),'-c','1',str(mono)],env=env,check=True)
                with sf.SoundFile(mono) as src,sf.SoundFile(path,'w',16000,1,subtype='PCM_16') as out:
                    for block in src.blocks(blocksize=65536,dtype='int16'):out.write(block)
                with sf.SoundFile(mono) as src,sf.SoundFile(path) as restored:
                    assert src.frames==restored.frames
                    for a,b in zip(src.blocks(blocksize=65536,dtype='int16'),restored.blocks(blocksize=65536,dtype='int16')):
                        assert np.array_equal(a,b)
                with mono.open('rb') as stream:wave_hash=hashlib.file_digest(stream,'sha256').hexdigest()
                with (args.output/'preprocessing.jsonl').open('a') as log:
                    log.write(json.dumps(dict(uri=uri,sox=sox,command=['sox','original.wav','-c','1','mono.wav'],
                                              source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),mono_wav_sha256=wave_hash,
                                              lossless_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))+'\n')
        inputs.append((uri,path))
else:
    rows = json.loads((root / 'data/ami/manifest.json').read_text())
    rows = [r for r in rows if r['channel'] == args.mode]
    inputs = [(r['session'], root / 'data/ami' / r['file']) for r in rows]
    roster = set((root / 'src/pyami/lists/test.meetings.txt').read_text().split())
    if len(inputs) != 16 or {k for k,_ in inputs} != roster:
        raise RuntimeError('AMI test set is incomplete')
    for row, (_, path) in zip(rows, inputs):
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError(f'Audio changed: {path}')
for uri, path in inputs:
    start = time.monotonic()
    print('inference', uri, path, flush=True)
    if args.model == 'community':
        if args.preload:
            import torchaudio
            waveform,rate=torchaudio.load(path)
            annotation=pipeline({'uri':uri,'waveform':waveform,'sample_rate':rate}).speaker_diarization
            del waveform
        else:
            annotation=pipeline(str(path)).speaker_diarization
    else:
        annotation = pipeline(str(path), sess_name=uri)
    annotation.uri = uri
    hyp = args.output / (uri + '.rttm')
    with hyp.open('w') as out:
        annotation.write_rttm(out)
    if args.compare_first and not records:
        direct=(args.compare_first/hyp.name).read_bytes()
        if hyp.read_bytes()!=direct:raise RuntimeError(f'Preload equivalence failed at {uri}')
        (args.output/'preload-parity.json').write_text(json.dumps(dict(uri=uri,direct=str(args.compare_first/hyp.name),
            sha256=hashlib.sha256(direct).hexdigest()),indent=2)+'\n')
    records.append(dict(uri=uri, seconds=time.monotonic()-start,
                        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        output_sha256=hashlib.sha256(hyp.read_bytes()).hexdigest()))
    (args.output / 'recordings.json').write_text(json.dumps(records, indent=2)+'\n')
if args.mode == 'smoke' or args.inference_only:
    sys.exit(0)
if args.model == 'community':
    from community_score import score_recordings
    score_recordings(args.output, args.mode, root, pipeline.get_metric())

else:
    if args.mode=='voxconverse':
        ref=args.output/'reference.txt'
        ref.write_text(''.join((corpus/'refs'/(uid+'.rttm')).read_text()+'\n' for uid,_ in inputs))
    elif args.mode in ('nsf','msdwild','ramc','ava'):
        ref=corpus/'rttm'
    else:
        corpus={'sdm':'AMI','aishell4':'AISHELL4','alimeeting':'AliMeeting'}[args.mode]
        ref = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test' / corpus / 'rttm'
    score_py = root / 'src/diarizen/dscore/score.py'
    cmd = [sys.executable, str(score_py), '-r', str(ref), '-s',
           *map(str, sorted(args.output.glob('*.rttm'))), '--collar', '0', '--n_digits', '15']
    with (args.output / 'dscore.txt').open('w') as f:
        subprocess.run(cmd,stdout=f,check=True)
