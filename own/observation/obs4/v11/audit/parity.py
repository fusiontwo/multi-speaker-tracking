"""Compare single-action replay on NOTSOFAR PCM + frozen backbone outputs with the sealed four-action diagnostic."""
from pathlib import Path
import os, sys, hashlib, json
import numpy as np, torch
from v11.decide import One
from v9.cache import real
import v9.features as feats
from unittest.mock import patch

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def no_gt(event,args):
    if event=='open' and any(q in str(args[0]) for q in ('gt_meeting','gt_transcription','_ref.npz','.rttm')):
        raise AssertionError('Annotation read attempted')
sys.addaudithook(no_gt)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
manifest=Path('v9/configs/test.json')
report=dict(manifest=digest(manifest),hashes={k:digest(k) for k in ['v9/features.py','v9/cache.py','v11/decide.py','v11/train.py','v9/model.py','v11/ckpt/policy13.pt','v9/ckpt/raw13.pt','v9/ckpt/all13.pt']},runs=[])
for descriptor in json.loads(manifest.read_text())[:int(sys.argv[1]) if len(sys.argv)>1 else 1]:
    r={k:descriptor[k] for k in ('id','paths')}
    inp=real(r,'test')
    policy=One()
    output=[]
    original=feats.detailed
    calls=[]
    def count(x,z,g):
        calls.append(int(g))
        return original(x,z,g)
    with patch.object(feats,'detailed',count),torch.inference_mode():
        for j in range(len(inp[0])):
            o=policy.run(*(a[j:j+1] for a in inp))
            assert len(calls)==j+1 and calls[-1]==o['action']//2
            output.append(o)
    del inp
    run=dict(id=r['id'],blocks=len(output),actions=np.bincount([o['action'] for o in output],minlength=4).tolist(),accepted=sum(o['accept'] for o in output),detail_calls=len(calls))
    p=Path("v11/results/test_"+r['id']+'.npz')
    run['diagnostic_sha256']=digest(p)
    with np.load(p) as z:
        for key,k in [('action','action_route'),('accept','accepted'),('rank','utility'),('rates','rates'),('activity','hyp_route')]:
            x=np.stack([o[key] for o in output])
            if key=='activity':x=np.packbits(x[:,0],axis=2)
            y=z[k]
            assert x.shape==y.shape
            if key in ('rates','rank'):run[key+'_max_abs_err']=float(abs(x-y).max())
            else:run[key+'_mismatch']=int((x!=y).sum())
    print(run,flush=True)
    report['runs'].append(run)
Path('v11/audit/parity.json').write_text(json.dumps(report,indent=2))
assert not any(v for r in report['runs'] for k,v in r.items() if k.endswith('mismatch'))
