"""Trace the Community-1 inference stages for one full recording on one CPU."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import inspect
import subprocess
import sys

import numpy as np
import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications

parser=argparse.ArgumentParser()
parser.add_argument('audio',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--source-tree',type=Path)
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
sources = {}
if args.source_tree:
    tree = args.source_tree.resolve()
    revision = subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip()
    for relative in ('core/pipeline.py','pipelines/speaker_diarization.py','pipelines/clustering.py','utils/vbx.py'):
        module = __import__('pyannote.audio.'+relative[:-3].replace('/','.'),fromlist=['__file__'])
        path = Path(inspect.getfile(module)).resolve()
        blob = subprocess.check_output(['git','-C',tree,'show',revision+':src/pyannote/audio/'+relative])
        assert path.read_bytes() == blob, path
        sources[relative] = dict(path=str(path),sha256=hashlib.sha256(blob).hexdigest(),revision=revision)
assert not torch.cuda.is_available()
torch.set_num_threads(2)
with torch.serialization.safe_globals([Problem,Resolution,Specifications]):
    pipeline=Pipeline.from_pretrained(root/'models/community')
signal,rate=torchaudio.load(args.audio)
uid=args.audio.stem
assert signal.shape[0]==1 and rate==16000
args.output.mkdir(exist_ok=False,parents=True)
stages={}
def save_stage(name,value,**kwargs):
    if value is None or 'completed' in kwargs:return
    value=value if isinstance(value,np.ndarray) else value.data
    array=np.asarray(value)
    assert array.dtype!=object
    np.savez_compressed(args.output/(name+'.npz'),data=array)
    stages[name]=dict(shape=list(array.shape),dtype=str(array.dtype),sha256=hashlib.sha256(array.tobytes()).hexdigest())
save_stage('input',signal.numpy())
output=pipeline({'uri':uid,'waveform':signal,'sample_rate':rate},hook=save_stage)
annotation=getattr(output,'speaker_diarization',output)
with (args.output/(uid+'.rttm')).open('w') as stream:
    annotation.write_rttm(stream)
report=dict(audio=uid,raw_sha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(),python=sys.executable,
            versions={k:metadata.version(k) for k in ('pyannote.audio','pyannote.core','pyannote.metrics','numpy','scipy','scikit-learn','torch','torchaudio')},
            stages=stages,output_sha256=hashlib.sha256((args.output/(uid+'.rttm')).read_bytes()).hexdigest())
if sources:
    report['source_files']=sources
(args.output/'recordings.json').write_text(json.dumps(report,indent=2)+'\n')
