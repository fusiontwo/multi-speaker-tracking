"""Validate only policy causality after the common backbone tensors are available."""
import json
from pathlib import Path
import numpy as np
from models.policy import State,chosen,load_policy,route,intervene
from models.scout import scout

def main():
    raw=Path("results/raw")
    name="dev_0000.npz"
    with np.load(raw/("audio_"+name)) as au,np.load(raw/("ac_"+name)) as ac,np.load(raw/("pc_"+name)) as pc:
        x=au['x'][0].reshape(24,3840,8)
        xyz=au['xyz'][0]
        args=[ac['p'][0].reshape(24,24,8),ac['h'][0].astype('f'),ac['activity'][0].astype('f'),
              pc['az'][0].astype('f'),pc['mean'][0,:,3].astype('f'),scout(x)]
    common=State().common(*args)
    altered=[z.copy() for z in args]
    for z in altered:
        z[12:]=z[:12][::-1]
    pert=State().common(*altered)
    for k in common:
        np.testing.assert_array_equal(common[k][:12],pert[k][:12])
    report={}
    for method in ['m5_13','m6_13']:
        model,floor=load_policy(method)
        a=route(model,common,floor=floor)[0]
        h,q,_=chosen(x,xyz,common,a)
        state=State()
        online=[]
        for i in range(24):
            current=state.common(*(z[i:i+1] for z in args))
            action=route(model,current,floor=floor)[0]
            hyp,prob,_=chosen(x[i:i+1],xyz,current,action)
            online.append((action,hyp,prob))
        act,hyps,probs=map(np.concatenate,zip(*online))
        assert np.array_equal(a,act)
        assert np.array_equal(h,hyps)
        assert np.all((common['p']<.5)|h)
        report[method]=dict(served=int((a>=0).sum()),max_score_change=float(np.abs(q-probs).max()))
    with np.load(raw/("choices_audio_"+name)) as c:
        for action in range(4):
            h,q,_=chosen(x,xyz,common,np.full(24,action))
            target,ref,_=intervene(common,c['ab'[action//2]][:24],action%2)
            assert np.array_equal(h,target)
            report[str(action)]=dict(identical_hyp=True,max_error=float(np.abs(q-ref).max()))
    print(report)
    (raw/'phase_policycheck.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    main()
