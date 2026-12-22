"""Separate sensitivity of on-CPU encoder quantization and local weight rounding."""
from v14.infer import pair,paired,records,read,root,np,torch
from v14.score import write,references,identity,mapped,ordered
from models.nemo_score import reference
import sys
def errors(y,h):
    true=y.sum(1);pred=h.sum(1)
    return np.maximum(true,pred).sum()-(mapped(y,h,identity(y,h))&y).sum()
def compare():
    mask,y,ids=reference(272701,False)
    rows=[]
    for f in sorted((root/'results').glob('paced_*_q8.npz')):
        with np.load(f) as a,np.load(str(f).replace('_q8.npz','.npz')) as b:
            n=min(len(a['activity']),len(b['activity']))
            assert np.array_equal(a['frame'][:n],b['frame'][:n])
            idx=a['frame'][:n].ravel()+6000
            assert mask[idx].all()
            truth=y[mask.cumsum()[idx]-1]
            for source,q in [('q8',a),('fp32',b)]:
                for key in ['base','activity']:
                    h=q[key][:n].reshape(-1,8)>=.5
                    rows.append(dict(file=f.name,precision=source,model=key,blocks=n,reference=truth.sum(),DER=errors(truth,h)/truth.sum()))
    write(root/'results/pcm_sensitivity.csv',rows)
def weights():
    torch.set_num_threads(1)
    models=pair(13,False);rows=[]
    with torch.no_grad():
        for m,t in models:
            for l in m.net:
                if isinstance(l,torch.nn.Linear):
                    s=l.weight.abs().amax(1,keepdim=True).clamp_min(1e-9)/127
                    l.weight.copy_((l.weight/s).round()*s)
    for r,mask,y in references('ov30'):
        f=r['id']+'.npz'
        d=read(root/'cache'/f);h,tr=paired(d)
        pred=ordered(h['route'],mask)
        with np.load(root/'results'/f) as z:
            ref=ordered(np.unpackbits(z['hyp_route'],axis=2).astype(bool),mask)
            rows.append(dict(id=r['id'],blocks=len(d['p']),flips=(z['action_route']!=tr['action_route']).sum(),bits=(ref!=pred).sum(),ref=y.sum(),original=errors(y,ref),rounded=errors(y,pred)))
    write(root/'results/weight_sensitivity.csv',rows)
    print({k:sum(r[k] for r in rows) for k in list(rows[0])[1:]})
if __name__=='__main__':
    compare()
    if 'pcm' not in sys.argv:weights()
