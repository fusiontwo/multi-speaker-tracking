"""Blind streaming replay at the V12 adapter boundary. Run from OBS4 with THREADS=1."""
from pathlib import Path
import os,sys,json,hashlib
from unittest.mock import patch
import numpy as np,torch
from v14.infer import Step
import v14.infer as feat
from v12.spatial import chunks

assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
root=Path('v14')
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def guard(event,args):
    if event=='open' and any(t in str(args[0]) for t in ('.rttm','gt_transcription','gt_meeting','_ref.npz','/forced/','fit_','TextGrid')):
        raise AssertionError('reference or training file opened')
sys.addaudithook(guard)
manifest=root/'ov30/ov30.json'
m=json.loads(manifest.read_text())
rows=[{k:r[k] for k in ('id','paths','frames')} for r in m];del m
assert len(set(r['id'] for r in rows))==len(rows)==9
engine=Step()
report=dict(hashes={str(p):digest(p) for p in (manifest,Path('v13/ckpt/full13.pt'),Path('v13/step.py'),root/'model.py',root/'ckpt/full13.pt',root/'infer.py',Path('v12/spatial.py'),'v9/features.py')},records=[])
original=feat.detailed
for r in rows:
    key=r['id']
    ac=root/'cache'/(key+'_ac.npz')
    pc=root/'cache'/(key+'_pc.npz')
    with np.load(ac) as a,np.load(pc) as z:
        assert set(a.files)=={'p','h','activity'} and set(z.files)=={'az','mid'}
        values=[a['p'].reshape(-1,24,8),a['h'].astype('f'),a['activity'].astype('f'),z['mid'].astype('f'),z['az'].astype('f')]
    n=(r['frames']+3839)//3840
    assert all(len(x)==n and np.isfinite(x).all() for x in values)
    engine.reset()
    assert not engine.hist.count.any() and not any(a.n.any() for a in engine.ref)
    calls=[];outputs=[]
    def count(x,z,g):
        assert len(x)==1
        calls.append(int(g))
        return original(x,z,g)
    with patch.object(feat,'detailed',count),torch.inference_mode():
        i=0
        for group in chunks(r):
            for x in group:
                o=engine.run(x[None],*(v[i:i+1] for v in values))
                assert len(calls)==i+1 and calls[-1]==o['action'][0]
                outputs.append(o)
                i+=1
    assert i==n
    act=np.concatenate([o['action'] for o in outputs])
    b=np.concatenate([o['activity'] for o in outputs])
    slot=np.concatenate([o['slot'] for o in outputs])
    u=np.concatenate([o['utility'] for o in outputs])
    rates=np.stack([np.concatenate([o[k] for o in outputs]) for k in ['correct','excess']],axis=-1)
    assert not ((values[0]>=.5)&~b).any()
    f=Path('v14/results')/(key+'.npz')
    with np.load(f) as z:
        refact=z['action_route'];refb=np.unpackbits(z['hyp_route'],axis=-1);refslot=z['slot'];refu=z['utility']
        assert act.shape==refact.shape and b.shape==refb.shape and slot.shape==refslot.shape and u.shape==refu.shape
        bb=np.flatnonzero((b!=refb).any((1,2)))
        aa=np.flatnonzero(act!=refact)
        same=act==refact
        delta=abs(z['rates'][np.arange(n),act].astype('f')-rates)
        details=[dict(index=int(j),single=act[j].item(),batch=refact[j].item(),single_u=u[j].tolist(),batch_u=refu[j].tolist(),slot=slot[j].tolist()) for j in np.union1d(aa,bb)]
        run=dict(id=key,blocks=n,details=len(calls),actions=np.bincount(act,minlength=2).tolist(),both_zero=int((u==0).all(1).sum()),actions_changed=len(aa),slots_changed=int((slot!=refslot).sum()),activity_blocks_changed=len(bb),activity_bits_changed=int((b!=refb).sum()),max_abs_utility=float(abs(u-refu).max()),max_abs_rate_same_group=float(delta[same].max()),differences=details,hashes={str(p):digest(p) for p in (ac,pc,f)})
    report['records'].append(run)
    print({k:v for k,v in run.items() if k!='hashes'},flush=True)
totals={k:sum(r[k] for r in report['records']) for k in ['blocks','details','both_zero','actions_changed','slots_changed','activity_blocks_changed','activity_bits_changed']}
report['totals']=totals
print(totals)
(Path('v14/parity.json')).write_text(json.dumps(report,indent=2))
assert not (totals['actions_changed'] or totals['slots_changed'] or totals['activity_bits_changed'])
