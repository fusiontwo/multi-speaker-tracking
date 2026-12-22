"""Identify whether remaining action differences survive matched numeric batch size."""
import json, os, torch, numpy as np
from v11.decide import policy
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
r=json.load(open('v11/audit/parity.json'))['runs']
print({k:sum(row[k] for row in r) for k in ['accepted','blocks','detail_calls','action_mismatch','accept_mismatch','activity_mismatch']})
m=policy(13)
for row in r:
    if not row['action_mismatch']:continue
    tag='test_'+row['id']+'.npz'
    scout=np.load('v9/cache/'+tag)['scout'].astype('f')
    with np.load('v11/results/'+tag) as z:
        a=z['action_route']
        rank=z['utility']
        assert np.array_equal(m.choose(scout)[0],a)
        for i,x in enumerate(scout):
            pred,accepted,_,scores,_=m.choose(x[None])
            if pred[0]!=a[i]:
                print(tag,i,pred,accepted,scores, a[i],rank[i],z['accepted'][i])
                print('identical outputs between arms',np.array_equal(z['hyp_arm'+str(pred[0])][i],z['hyp_arm'+str(a[i])][i]))
