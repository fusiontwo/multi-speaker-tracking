import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(os.environ.get('ASL_ROOT', Path(__file__).resolve().parents[1]))
DATA = ROOT.parent/'data'
LEGACY = ROOT.parents[1]/'motivation_exp'
SR = 16000

def model_output_length(estimate,length,max_pad=512):
    """Preserve time zero; zero-fill only a missing short convolution tail.

    References are never shortened. Missing tail samples remain errors in the
    full-duration metric. Reject unexpectedly large shortages rather than hide
    an alignment failure. The caller records original model output lengths.
    """
    estimate=np.asarray(estimate,dtype=np.float32).ravel()
    missing=length-len(estimate)
    if missing>max_pad:raise ValueError(f'Model output is short by {missing} samples, above allowed {max_pad}')
    return np.pad(estimate,(0,max(0,missing)))[:length]

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda x: x.item() if isinstance(x, np.generic) else str(x))+'\n')
    tmp.replace(path)

def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
        f.flush()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def fingerprint(cfg):
    executed_source=Path(__file__).resolve().parent
    src = {p.name: sha(p) for p in sorted(executed_source.glob('*.py'))}
    return hashlib.sha256(json.dumps(dict(cfg=cfg, sources=src), sort_keys=True).encode()).hexdigest()

def load_manifest(dataset, split, override=None):
    if override:
        path=Path(override)
        if path.suffix=='.json':return json.loads(path.read_text())
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt') as f:return [json.loads(line) for line in f if line.strip()]
    with gzip.open(DATA/dataset/'manifests'/f'{split}.jsonl.gz','rt') as f:
        return [json.loads(line) for line in f]

def load_audio(row, start=0., end=None, mono=False):
    n0 = round(start*row['sample_rate'])
    n1 = round(end*row['sample_rate']) if end is not None else row['num_samples']
    chunks=[]
    for entry in row['audio_files'][:1] if mono else row['audio_files']:
        x,sr=sf.read(entry['path'],start=n0,stop=n1,dtype='float32',always_2d=True)
        if sr != SR: raise ValueError(f'Expected original {SR} Hz: {entry["path"]}')
        chunks.append(x[:,entry['file_channels'][:1] if mono else entry['file_channels']])
    if len({len(x) for x in chunks}) != 1: raise ValueError('Unsynchronized channel lengths')
    return np.concatenate(chunks,axis=1)

def safe_id(value):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', value)

def clipped_segments(segments, start, end):
    return [dict(s,start=max(start,s['start'])-start,end=min(end,s['end'])-start)
            for s in segments if s['end']>start and s['start']<end]

def normalize(text):
    text=re.sub(r'<[^>]*>|\[[^]]*\]', ' ', text).lower()
    return ' '.join(re.sub(r"[^a-z0-9' ]", ' ', text).split())

def progress(stage, **kw):
    print(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,**kw)),flush=True)
