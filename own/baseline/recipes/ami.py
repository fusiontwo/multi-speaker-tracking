"""Run the released DiariZen or Community-1 pipeline and its AMI scorer."""
import argparse
from contextlib import nullcontext
import fcntl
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
parser.add_argument('mode', choices=['smoke', 'sdm', 'ihm', 'aishell4', 'alimeeting','voxconverse','nsf','msdwild','ramc','ava','dihard3-sample'])
parser.add_argument('output', type=Path)
parser.add_argument('--diarizen-batch', type=int, help='memory-only segmentation and embedding minibatch override')
parser.add_argument('--smoke-file',type=Path)
parser.add_argument('--preload',action='store_true',help='use the Community-1 model card waveform input')
parser.add_argument('--compare-first',type=Path,help='require first preloaded recording RTTM to match the filename-based run')
parser.add_argument('--inference-only',action='store_true',help='generate DiCoW masks without assigning a standalone diarization score')
parser.add_argument('--resume', action='store_true', help='verify completed inputs and RTTMs before continuing an interrupted run')
parser.add_argument('--sox-repeatable', action='store_true', help='AISHELL-4 only: add the documented SoX -R flag so the dither of the mono conversion has a fixed seed')
parser.add_argument('--share-identical-mono', type=Path, help='AISHELL-4 only: hard-link the lossless mono file of this earlier run when the newly converted PCM has the same SHA-256')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
if args.model == 'community' and args.mode != 'smoke' and not (args.preload or args.compare_first or args.inference_only):
    # The release benchmark scores the unrounded output and performs optimal speaker assignment.
    command = [sys.executable, str(base/'recipes/community_benchmark.py'), args.mode, str(args.output)]
    os.execv(sys.executable, command)
command_path = args.output / 'command.json'
command = [sys.executable, *[arg for arg in sys.argv if arg != '--resume']]
args.output.parent.mkdir(parents=True, exist_ok=True)
with (args.output.parent/('.'+args.output.name+'.start.lock')).open('a') as start_lock:
    fcntl.flock(start_lock, fcntl.LOCK_EX)
    managed = args.model.startswith('diarizen') and args.output.parent.resolve()==root/'outputs'
    if managed and command_path.is_file() and (args.output/'.run.lock').is_file():
        # Another queue may have started this exact condition while we were waiting for the GPU.
        args.resume = True
    args.output.mkdir(exist_ok=args.resume)
    run_lock = (args.output / '.run.lock').open('a')
    skip_busy = os.environ.get('DIARIZEN_SKIP_BUSY') == '1'
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX if args.resume and not skip_busy else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if not skip_busy:
            raise
        print('Another process owns this run', args.output, flush=True)
        sys.exit(os.EX_TEMPFAIL)
    # a run from before command.json was recorded (diarizen-gpu-batch4-sdm) may only be verified, never extended
    legacy = args.resume and not command_path.is_file() and (args.output / 'recordings.json').is_file()
    if args.resume and command_path.is_file():
        previous = json.loads(command_path.read_text())
        if previous[0] != command[0] or previous[2:] != command[2:] or Path(previous[1]).resolve() != Path(command[1]).resolve():
            raise ValueError(f'The requested run differs from the command saved in {command_path}')
    elif not legacy:  # Verified preprocessing can precede the first model invocation.
        if args.resume and any(args.output.glob('*.rttm')):
            raise RuntimeError(f'{args.output} has unbound hypotheses without a command or recordings manifest')
        pending = command_path.with_suffix('.pending')
        pending.write_text(json.dumps(command, indent=2) + '\n')
        pending.replace(command_path)
def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
        return digest.hexdigest()
if args.model != 'community' and args.mode == 'ihm' and not args.inference_only:
    parser.error('DiariZen reports AMI-SDM')

def load_pipeline():
    if args.model == 'community':
        from pyannote.audio import Pipeline
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        with torch.serialization.safe_globals([Problem, Resolution, Specifications]):
            pipeline = Pipeline.from_pretrained(root / 'models/community')
        pipeline.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        return pipeline
    from diarizen.pipelines.inference import DiariZenPipeline
    if fraction := os.environ.get('DIARIZEN_CUDA_MEMORY_FRACTION'):
        assert torch.cuda.is_available() and 0 < float(fraction) <= 1
        torch.cuda.set_per_process_memory_fraction(float(fraction))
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
        return DiariZenPipeline(root / 'models' / args.model,
                               str(root / 'models/embedding/pytorch_model.bin'), config_parse=options)


pipeline = None
record_path = args.output / 'recordings.json'
records = json.loads(record_path.read_text()) if args.resume and record_path.is_file() else []
completed = {record['uri']: record for record in records}
assert len(records) == len(completed)
prep_path = args.output / 'preprocessing.jsonl'
preprocessed = {r['uri']: r for r in map(json.loads, prep_path.read_text().splitlines())} if args.resume and prep_path.is_file() else {}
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
elif args.mode in ('nsf','msdwild','ramc','ava','dihard3-sample'):
    corpus=root/'data/ava-avd/fixed-window' if args.mode=='ava' else root/'data/diarization-benchmarks'/args.mode
    rows=json.loads((corpus/'manifest.json').read_text())
    assert len(rows)==len({r['uid'] for r in rows})=={'nsf':160,'msdwild':490,'ramc':43,'ava':54,'dihard3-sample':1}[args.mode]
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
            if uri in preprocessed:
                assert sha(raw) == preprocessed[uri]['source_sha256'] and sha(path) == preprocessed[uri]['lossless_sha256']
                inputs.append((uri,path))
                continue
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
                sox_flags=['-R'] if args.sox_repeatable else []
                subprocess.run([sox,*sox_flags,str(original),'-c','1',str(mono)],env=env,check=True)
                with sf.SoundFile(mono) as src,sf.SoundFile(path,'w',16000,1,subtype='PCM_16') as out:
                    for block in src.blocks(blocksize=65536,dtype='int16'):out.write(block)
                with sf.SoundFile(mono) as src,sf.SoundFile(path) as restored:
                    assert src.frames==restored.frames
                    for a,b in zip(src.blocks(blocksize=65536,dtype='int16'),restored.blocks(blocksize=65536,dtype='int16')):
                        assert np.array_equal(a,b)
                wave_hash=sha(mono)
                if args.share_identical_mono:
                    earlier={r['uri']:r for r in map(json.loads,(args.share_identical_mono/'preprocessing.jsonl').read_text().splitlines())}.get(uri)
                    twin=args.share_identical_mono/(uri+'.flac')
                    if earlier and earlier['mono_wav_sha256']==wave_hash and sha(twin)==earlier['lossless_sha256']:
                        # Same PCM from an independent conversion: keep one lossless copy on the nearly full disk.
                        path.unlink()
                        os.link(twin,path)
                with (args.output/'preprocessing.jsonl').open('a') as log:
                    log.write(json.dumps(dict(uri=uri,sox=sox,command=['sox',*sox_flags,'original.wav','-c','1','mono.wav'],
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
assert set(completed) <= {uri for uri, _ in inputs}
already_scored = (args.resume and args.model.startswith('diarizen') and len(inputs) == len(completed)
                  and (args.output / 'dscore.txt').is_file()
                  and '*** OVERALL ***' in (args.output / 'dscore.txt').read_text())
for uri, path in inputs:
    if uri in completed:
        assert sha(path) == completed[uri]['input_sha256']
        assert sha(args.output / (uri + '.rttm')) == completed[uri]['output_sha256']
        continue
    if 'legacy' in globals() and legacy:
        raise RuntimeError(f'{args.output} has no command.json: it can be verified but not extended ({uri} is missing)')
    colocated = os.environ.get('DIARIZEN_WHILE_PROCESS')
    if colocated and not Path(f'/proc/{int(colocated)}').is_dir():
        print('Colocated process finished. Verified recordings have been saved.',flush=True)
        sys.exit(0)
    if pipeline is None:
        pipeline = load_pipeline()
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
    partial = hyp.with_suffix('.rttm.partial')
    with partial.open('w') as out:
        annotation.write_rttm(out)
    partial.replace(hyp)
    if args.compare_first and not records:
        direct=(args.compare_first/hyp.name).read_bytes()
        if hyp.read_bytes()!=direct:raise RuntimeError(f'Preload equivalence failed at {uri}')
        (args.output/'preload-parity.json').write_text(json.dumps(dict(uri=uri,direct=str(args.compare_first/hyp.name),
            sha256=hashlib.sha256(direct).hexdigest()),indent=2)+'\n')
    records.append(dict(uri=uri, seconds=time.monotonic()-start,
                        device='cuda' if torch.cuda.is_available() else 'cpu', torch=str(torch.__version__),
                        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        output_sha256=hashlib.sha256(hyp.read_bytes()).hexdigest()))
    temporary = record_path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(records, indent=2)+'\n')
    temporary.replace(record_path)
if args.mode == 'smoke' or args.inference_only or already_scored:
    sys.exit(0)
if args.model == 'community':
    from community_score import score_recordings
    if pipeline is None:
        pipeline = load_pipeline()
    score_recordings(args.output, args.mode, root, pipeline.get_metric())

else:
    if args.mode=='voxconverse':
        ref=args.output/'reference.txt'
        from diarizen_vox_score import reference
        ref.write_bytes(reference(corpus, rows))
    elif args.mode=='nsf':
        origin=json.loads((base/'evidence/inputs/diarizen-nsf-reference.json').read_text())
        assert origin['training_normalized_exact']==origin['training_speaker_partition_exact']==526
        ref=root/'data/diarizen-nsf-reference/rttm'
        assert sha(ref)==origin['test_rttm_sha256']
        (args.output/'reference.sha256.json').write_text(json.dumps({'reference':str(ref),'sha256':sha(ref)},indent=2)+'\n')
    elif args.mode in ('msdwild','ramc','ava','dihard3-sample'):
        ref=corpus/'rttm'
    else:
        corpus={'sdm':'AMI','aishell4':'AISHELL4','alimeeting':'AliMeeting'}[args.mode]
        ref = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test' / corpus / 'rttm'
    score_py = root / 'src/diarizen/dscore/score.py'
    cmd = [sys.executable, str(score_py), '-r', str(ref), '-s',
           *map(str, sorted(args.output.glob('*.rttm'))), '--collar', '0', '--n_digits', '15']
    score_path = args.output / 'dscore.txt'
    pending = score_path.with_suffix('.txt.partial')
    with pending.open('w') as f:
        subprocess.run(cmd,stdout=f,check=True)
    pending.replace(score_path)
