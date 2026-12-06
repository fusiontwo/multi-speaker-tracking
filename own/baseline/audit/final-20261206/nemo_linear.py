"""Resolve the next module boundary after matching the measured first native GELU."""
import json,sys
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent/'nemo'
def read(p):return json.loads(p.read_bytes())
def write(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=1));tmp.replace(p)
traces=[read(d/'intervention/first/trace.json'),read(d/'B/trace.json')]
first=next((i,a,b) for i,(a,b) in enumerate(zip(*(r['calls'] for r in traces),strict=True)) if a['output']!=b['output'])
i,a,b=first
assert a['name']==b['name']=='encoder.layers.0.ffn.net.3' and a['type']==b['type']=='Linear' and a['inputs']==b['inputs']
for side,c in zip(('A','B'),(a,b)):
    p=d/'linear'/side/'target.json'
    if not p.is_file():write(p,dict(call=i,entry=c['entry'],name=c['name'],leaves={
        'inputs':dict(path=[0,0],bound=c['inputs'][0][0]),'output':dict(path=[],bound=c['output'])}))
if all((d/'linear'/k/'trace.json').is_file() for k in ('A','B')):
    rr={}
    for group in ('inputs','output'):
        x,y=[np.load(d/'linear'/k/(group+'.npy'),mmap_mode='r') for k in ('A','B')]
        err=np.abs(x-y);rr[group]=dict(n=err.size,different=int(np.count_nonzero(err)),max_abs=float(err.max()))
    weights=[read(d/'linear'/k/'weights.json') for k in ('A','B')]
    write(d/'linear/comparison.json',dict(name=a['name'],call=i,after_first_gelu_matched=True,
               weight_equal=weights[0]['weight']==weights[1]['weight'],bias_equal=weights[0]['bias']==weights[1]['bias'],
               differences=rr,local_dtypes=weights))
