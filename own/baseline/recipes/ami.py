"""Run the released DiariZen or Community-1 pipeline and its AMI scorer."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

parser = argparse.ArgumentParser()
parser.add_argument('model', choices=['community', 'diarizen', 'diarizen-v2'])
parser.add_argument('mode', choices=['smoke', 'sdm', 'ihm', 'aishell4', 'alimeeting','voxconverse'])
parser.add_argument('output', type=Path)
parser.add_argument('--diarizen-batch', type=int, help='memory-only segmentation and embedding minibatch override')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
args.output.mkdir(parents=True, exist_ok=False)
(args.output/'command.json').write_text(json.dumps([sys.executable,*sys.argv],indent=2)+'\n')
if args.model != 'community' and args.mode == 'ihm':
    parser.error('DiariZen reports AMI-SDM')
if args.mode=='voxconverse' and args.model!='community':
    parser.error('VoxConverse is a Community-1 release benchmark')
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
    inputs = [('EN2002a_30s', root / 'src/diarizen/example/EN2002a_30s.wav')]
elif args.mode=='voxconverse':
    corpus=root/'data/voxconverse'
    rows=json.loads((corpus/'manifest.json').read_text())
    assert len(rows)==len({r['uid'] for r in rows})==232
    inputs=[]
    for r in rows:
        path=corpus/'audio'/(r['uid']+'.flac')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['lossless_sha256']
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
            raw=root/'data/aishell4/test/wav'/(uri+'.flac')
            path=args.output/(uri+'.flac')
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(raw),'-af',
                            'pan=mono|c0<c0+c1+c2+c3+c4+c5+c6+c7','-c:a','flac',
                            '-sample_fmt','s32','-bits_per_raw_sample','24',str(path)],check=True)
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
        annotation = pipeline(str(path)).speaker_diarization
    else:
        annotation = pipeline(str(path), sess_name=uri)
    annotation.uri = uri
    hyp = args.output / (uri + '.rttm')
    with hyp.open('w') as out:
        annotation.write_rttm(out)
    records.append(dict(uri=uri, seconds=time.monotonic()-start,
                        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        output_sha256=hashlib.sha256(hyp.read_bytes()).hexdigest()))
    (args.output / 'recordings.json').write_text(json.dumps(records, indent=2)+'\n')
if args.mode == 'smoke':
    sys.exit(0)
if args.model == 'community':
    from pyannote.database.util import load_rttm, load_uem
    from pyannote.metrics.diarization import DiarizationErrorRate
    metric = DiarizationErrorRate(collar=0.0,skip_overlap=False)
    for uri, audio in inputs:
        if args.mode in ('sdm','ihm'):
            protocol = root / 'src/pyami'
            ref = load_rttm(protocol / 'only_words/rttms/test' / (uri+'.rttm'))[uri]
            uem = load_uem(protocol / 'uems/test' / (uri+'.uem'))[uri]
        else:
            import soundfile as sf
            from pyannote.core import Segment,Timeline
            if args.mode=='voxconverse':rttm=corpus/'refs'/(uri+'.rttm')
            elif args.mode=='aishell4':rttm=root/'data/aishell4/test/TextGrid'/(uri+'.rttm')
            else:rttm=reference/'rttm'
            ref=load_rttm(rttm)[uri]
            info=sf.info(audio)
            uem=Timeline([Segment(0,info.frames/info.samplerate)],uri=uri)
        hyp = load_rttm(args.output / (uri+'.rttm'))[uri]
        metric(ref, hyp, uem=uem)
    score = {'DER_percent':float(abs(metric))*100,
             'components':{k:float(v) for k,v in metric.accumulated_.items()}}
    (args.output / 'score.json').write_text(json.dumps(score,indent=2)+'\n')
    print(score)
else:
    corpus={'sdm':'AMI','aishell4':'AISHELL4','alimeeting':'AliMeeting'}[args.mode]
    ref = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test' / corpus / 'rttm'
    score_py = root / 'src/diarizen/dscore/score.py'
    cmd = [sys.executable, str(score_py), '-r', str(ref), '-s',
           *map(str, sorted(args.output.glob('*.rttm'))), '--collar', '0', '--n_digits', '5']
    with (args.output / 'dscore.txt').open('w') as f:
        subprocess.run(cmd,stdout=f,check=True)
