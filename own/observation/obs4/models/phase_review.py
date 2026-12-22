"""Independent audit of the traffic available to affect utility. No model changes."""
import json
from pathlib import Path

import numpy as np

def audit(f):
    with np.load(f) as a:
        y=a['rates'].astype(float)
        obs=a['obs']
        u=a['utility'].sum(-1)
    rec,damage,fp,extra,conf=y.transpose(2,0,1)
    err=np.abs(u-(rec-extra-.25*damage-.12*fp))
    assert err.max()<2e-6
    threshold=1e-6
    diff=u.max(1)-u.min(1)>threshold
    benefit=u.max(1)>threshold
    g=np.maximum(0,u)
    same=abs(g[:,0]-g[:,2])<=threshold
    return dict(n=len(y),same_or_tied=int((~diff).sum()),disagree=int(diff.sum()),
                positive=int(benefit.sum()),positive_and_diff=int((benefit&diff).sum()),
                exclusively_raw_positive=int(((u[:,[1,3]].max(1)>threshold)&(u[:,[0,2]].max(1)<=threshold)).sum()),
                exclusively_resid_positive=int(((u[:,[0,2]].max(1)>threshold)&(u[:,[1,3]].max(1)<=threshold)).sum()),
                best_fixed=float(u.mean(0).max()),fixed=u.mean(0).tolist(),
                ceiling_fixed_call=float(u.max(1).mean()),ceiling_noop=float(g.max(1).mean()),
                ceiling_resid_only=float(g[:,[0,2]].max(1).mean()),ceiling_raw_only=float(g[:,[1,3]].max(1).mean()),
                ceiling_single_fixed_with_gate=float(g.mean(0).max()),
                max_equation_error=float(err.max()),positive_difference_after_gate=int((~same).sum()))

if __name__=='__main__':
    root=Path('results/raw')
    d={f.stem:audit(f) for f in sorted(root.glob("teacher_*.npz")) if f.stem in {"teacher_"+kind+"_"+split for kind in ["real","synth"] for split in ["train","dev"]}}
    print(d)
    (root/'phase_review.json').write_text(json.dumps(d,indent=2)+'\n')
