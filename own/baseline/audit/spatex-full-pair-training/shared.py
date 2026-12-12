import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ART=ROOT/'.artifacts'
TREE=ART/'src/spatex'
GATE=ART/'outputs/spatex-fixed4-retrain-20261202/gates'
CFG=GATE.parent/'run/config.json'
INPUT=HERE/'inputs'
HOLD='c18e62c504d5da135723252628f594b44c6f3147cec6a642a68a26da27934222'
RELEASE='99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815'
sys.path[:0]=[str(ROOT/'tools/spatex_fixed4_compat'),str(TREE)]
STEPS=12
CUES=('0','1','2','zero','shuffle0','shuffle1')


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def put(p,data):
    tmp=p.with_name('.'+p.name+'.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dump(p,x):
    put(p,(json.dumps(x,indent=1,allow_nan=False)+'\n').encode())


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hash(x):
    import torch
    h=hashlib.sha256()
    def walk(v):
        if isinstance(v,torch.Tensor):
            h.update(repr(('tensor',str(v.dtype),tuple(v.shape),tensor_hash(v))).encode())
        elif isinstance(v,dict):
            h.update(b'{')
            for k in sorted(v,key=repr):
                walk(k)
                walk(v[k])
            h.update(b'}')
        elif isinstance(v,(tuple,list)):
            h.update(type(v).__name__.encode())
            for e in v:
                walk(e)
            h.update(b']')
        else:
            h.update(repr((type(v).__name__,v)).encode())
    walk(x)
    return h.hexdigest()


def route(s,t):
    return dict(s['batch'],target=s['images'][t:t+1],azim_vec=s['cues'][t:t+1])


def targets(arm,j):
    if arm=='standard':
        return [0,0]
    assert arm=='paired'
    return [1,0] if j//4%2 else [0,1]


def filepath(split,i):
    return INPUT/f'{split}-{i:02}.pt'


def save_pt(p,value):
    import torch
    tmp=p.with_name('.'+p.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(value,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def get_pt(p,expected):
    import torch
    with p.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected
        f.seek(0)
        return torch.load(f,map_location='cpu',weights_only=True)
