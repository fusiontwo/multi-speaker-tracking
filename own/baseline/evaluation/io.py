from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np
import soundfile as sf

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]

def write_jsonl(path, rows):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def load_audio(recording, start=0, end=None, channels=None):
    """Read identical integer sample ranges, returning [sample, channel]. Never align/normalize.

    Multichannel files preserve interleaving. Multiple mono files are accepted only
    with a manifest synchronization authority and identical lengths/rates.
    No padding, truncation, resampling, inferred geometry, or channel duplication.
    """
    paths=recording['audio_paths']; info=[sf.info(p) for p in paths]
    if len(paths)>1:
        if not recording.get('synchronization_evidence'):raise ValueError('Unverified multi-file synchronization')
        if any(i.channels!=1 for i in info):raise ValueError('Multi-file input must consist of mono channels')
    if len({(i.samplerate,i.frames) for i in info})!=1:raise ValueError('Sample rates or lengths differ')
    sr=info[0].samplerate
    a=round(start*sr);b=info[0].frames if end is None else round(end*sr)
    if not 0<=a<b<=info[0].frames:raise ValueError('Invalid audio interval')
    out=np.concatenate([sf.read(p,start=a,stop=b,dtype='float32',always_2d=True)[0] for p in paths],axis=1)
    if channels is not None:
        if not channels or len(channels)!=len(set(channels)) or any(c<0 or c>=out.shape[1] for c in channels):
            raise ValueError('Invalid or duplicate channel index')
        out=out[:,channels]
    return out,sr
