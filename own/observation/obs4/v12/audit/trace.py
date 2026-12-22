"""Match every unlabelled fit input row against the training/dev manifests. No y read."""
import os,sys,hashlib,json,zipfile
from pathlib import Path
import numpy as np,torch
from v12.model import make
torch.set_num_threads(1)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def guard(event,args):
    if event=='open' and any(t in str(args[0]) for t in ('.rttm','gt_transcription','gt_meeting','_ref.npz','/forced/','TextGrid')):
        raise AssertionError('reference opened')
sys.addaudithook(guard)
root=Path('v12')
split={part:json.load(open('v9/configs/'+part+'.json')) for part in ['train','dev']}
split['holdout']=json.load(open('v12/holdout/holdout.json'))
split['aishell']=[json.loads(line) for line in open('data/splits/real_test.jsonl')]
for k in ['id','sha','paths','room','spk']:
    used=set()
    for part in ['train','dev','holdout']:
        vals={v for row in split[part] for v in ([row[k]] if isinstance(row[k],str) else row[k])}
        assert not used.intersection(vals)
        used.update(vals)
def records(part):
    if part.startswith('syn_'):names=[f'{part}_{i:04}' for i in range(32 if part.endswith('train') else 8)]
    else:names=[f"{part}_{r['id']}" for r in split[part]]
    for name in names:
        with np.load('v9/cache/'+name+'.npz') as z:d={k:z[k].astype('f') for k in ('p','common','scout','space')}
        if part.startswith('syn_'):
            assert len(d['p'])==384
            for start in range(0,384,24):yield make({k:v[start:start+24] for k,v in d.items()})
        elif part=='aishell':yield {k:v[::5] for k,v in make(d).items()}
        else:yield make(d)
results={}
for part in ['train','dev','syn_train','syn_dev','aishell']:
    file=root/'cache'/('fit_'+part+'.npz')
    h=hashlib.sha256()
    with zipfile.ZipFile(file) as f,f.open('x.npy') as x,f.open('logit.npy') as l:
        def header(z):
            assert np.lib.format.read_magic(z)==(1,0)
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(z)
            assert not fortran
            return shape,dtype
        xs,xt=header(x);ls,lt=header(l);total=0
        for n,d in enumerate(records(part),1):
            for k,stream,t in [('x',x,xt),('logit',l,lt)]:
                a=d[k].astype(t).tobytes();b=stream.read(len(a))
                assert a==b,(part,k,n)
                h.update(b)
            total+=len(d['x'])
        assert total==xs[0]==ls[0] and x.read(1)==b'' and l.read(1)==b''
    print(part,total,n,flush=True)
    results[part]=dict(records=n,blocks=total,interleaved_inputs_sha256=h.hexdigest())
(root/'audit/trace.json').write_text(json.dumps(results,indent=2))
