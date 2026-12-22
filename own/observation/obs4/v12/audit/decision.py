"""GT-free action coverage and FP16 trace caveat. Does not score against labels."""
import json
from pathlib import Path
import numpy as np
root=Path('v12')
report=json.loads((root/'audit/parity.json').read_text())
ckpt=max(json.loads((root/'logs/full13.json').read_text()),key=lambda x:x['score'])
print('fixed',ckpt['fixed'],'threshold',ckpt['t'])
totals={}
for r in report['records']:
    with np.load(root/'results'/(r['id']+'.npz')) as z:
        h=lambda model:np.unpackbits(z['hyp_'+model],axis=2).astype(bool)
        a=z['action_route'];u=z['utility'];n=len(a)
        both=(u==0).all(1)
        A=h('A');B=h('B');route=h('route')
        assert (route==np.where((a==0)[:,None,None],A,B)).all()
        assert (h('fixed')==[A,B][ckpt['fixed']]).all()
        b=h('nemotron')
        old=b.reshape(n,3,8,8)
        valid=z['valid'];slot=z['slot'];p=z['rates'].astype('f')
        expected=old[:,None]|((valid[:,None]&(p[...,0]-.35*(1-p[...,0])-.65*p[...,1]>=ckpt['t']))[...,None]&(np.arange(8)==slot[:,None,:,None,None]))
        expected=expected.reshape(n,2,24,8)
        actual=np.stack([A,B],1)
        diff=(expected!=actual)
        unequal=(A!=B).any((1,2))
        t=dict(blocks=n,valid_blocks=valid.any((1,2)).sum(),both_zero=both.sum(),A_chosen=(a==0).sum(),B_chosen=(a==1).sum(),different_arms=unequal.sum(),zero_but_different=(both&unequal).sum(),actionable_B=((a==1)&unequal).sum(),fixed_delta=(route!=h('fixed')).any((1,2)).sum(),tuned_dev_delta_bits=(b!=h('tuned_dev')).sum(),fp16_replay_changed=diff.sum(),fp16_route_changed=diff[np.arange(n),a].sum())
        for k,v in t.items():totals[k]=totals.get(k,0)+int(v)
print(totals)
(root/'audit/decision.json').write_text(json.dumps(totals,indent=2))
