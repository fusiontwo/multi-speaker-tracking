"""Independent 10ms scoring of NOTSOFAR after blind inference. No OBS4 imports."""
import csv,json
import numpy as np
from scipy.optimize import linear_sum_assignment
from pathlib import Path
models=('nemotron','tuned','route','B_gate','attn_gate','forced','B','arm0','arm1','arm2','arm3')
ref=Path('v11/results/test/paired.csv')
gold={(r['id'],r['model']):r for r in csv.DictReader(ref.open())}
counts={k:dict() for k in models}
errors=[]
ambiguous=[]
for rec in json.load(open('v9/configs/test.json')):
    id=rec['id']
    with np.load('v11/results/test_'+id+'.npz') as archive:
        n=(rec['frames']+159)//160
        y=np.zeros((n,len(rec['spk'])),bool)
        times=(np.arange(n)+.5)/100
        for e in json.load(open(rec['annot'])):
            lo,hi=times.searchsorted([e['start_time'],e['end_time']])
            y[lo:hi,rec['spk'].index(e['speaker_id'])]=1
        count=y.sum(1)
        for model in models:
            v=np.unpackbits(archive['hyp_'+model]).reshape(-1,8)[:n].astype(bool)
            matrix=y.T.astype('i8')@v
            ri,ci=linear_sum_assignment(matrix,maximize=True)
            if model=='nemotron':
                for a,b in zip(ri,ci):
                    if not matrix[a,b]:ambiguous.append([id,rec['spk'][a],int(b)])
                bci=ci
                baseline=v
            assert (v|baseline==v).all()
            delta=v.astype(int).sum(1)-count
            correct=matrix[ri,ci].sum()
            errors_n=np.maximum(count,v.sum(1)).sum()-correct
            extra=(v&~baseline)
            recovered=(extra[:,bci]&y).sum()
            bad=extra.sum()-recovered
            got=dict(ref=y.sum(),hits=correct,miss=-np.minimum(delta,0).sum(),fa=np.maximum(0,delta).sum(),err=errors_n,recovered=recovered,fp=bad,net=recovered-bad)
            for k,v in got.items():
                v=int(v)
                expected=int(gold[id,model][k])
                if v!=expected:errors.append((id,model,k,v,expected))
                counts[model][k]=counts[model].get(k,0)+v
print('checks',len(models)*13*len(got),'errors',len(errors),errors[:5],'unanchored slots',ambiguous)
Path('v11/audit/rescore.json').write_text(json.dumps(dict(sums=counts,errors=errors,unanchored=ambiguous),indent=2))
assert not errors
