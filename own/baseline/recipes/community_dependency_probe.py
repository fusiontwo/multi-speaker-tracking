"""Trace the Community-1 inference stages for one full recording on one CPU."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications

parser=argparse.ArgumentParser()
parser.add_argument('audio',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
args.output.mkdir(exist_ok=False,parents=True)
assert not torch.cuda.is_available()
torch.set_num_threads(2)
with torch.serialization.safe_globals([Problem,Resolution,Specifications]):
    pipeline=Pipeline.from_pretrained(root/'models/community')
signal,rate=torchaudio.load(args.audio)
uid=args.audio.stem
assert signal.shape[0]==1 and rate==16000
stages={}
def save_stage(name,value,**kwargs):
    if value is None or 'completed' in kwargs:return
    value=value if isinstance(value,np.ndarray) else value.data
    array=np.asarray(value)
    assert array.dtype!=object
    np.savez_compressed(args.output/(name+'.npz'),data=array)
    stages[name]=dict(shape=list(array.shape),dtype=str(array.dtype),sha256=hashlib.sha256(array.tobytes()).hexdigest())
save_stage('input',signal.numpy())
annotation=pipeline({'uri':uid,'waveform':signal,'sample_rate':rate},hook=save_stage).speaker_diarization
with (args.output/(uid+'.rttm')).open('w') as stream:
    annotation.write_rttm(stream)
report=dict(audio=uid,raw_sha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(),python=sys.executable,
            versions={k:metadata.version(k) for k in ('pyannote.audio','pyannote.core','pyannote.metrics','numpy','scipy','scikit-learn','torch','torchaudio')},
            stages=stages,output_sha256=hashlib.sha256((args.output/(uid+'.rttm')).read_bytes()).hexdigest())
(args.output/'recordings.json').write_text(json.dumps(report,indent=2)+'\n')
