"""Bound the exact real-valued native readout on recorded boxes in the second encoder block."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from verify import affine_box, controls, sha, TARGET, WEIGHTS

EPS = 1e-6
CUTS = ('attention_and_skip', 'resid1', 'norm1', 'hidden_and_skip', 'resid2', 'norm2', 'relu1', 'representation')


def outward(lo, hi):
    margin = 128 * np.finfo('f8').eps * np.maximum(1.,np.maximum(abs(lo),abs(hi)))
    return np.nextafter(lo-margin,-np.inf), np.nextafter(hi+margin,np.inf)


def norm(x, scale, bias):
    centered = x - x.mean(-1,keepdims=True)
    return centered / np.sqrt(np.mean(centered**2,axis=-1,keepdims=True)+EPS) * scale + bias


def norm_box(box, scale, bias):
    low, high=box
    ml, mh = outward(low.mean(), high.mean())
    l, u = outward(low-mh,high-ml)
    small = np.maximum(0.,np.maximum(l,-u))
    large = np.maximum(abs(l),abs(u))
    vl, vh = outward(np.mean(small**2),np.mean(large**2))
    dl, dh = outward(np.sqrt(max(vl,0.)+EPS),np.sqrt(vh+EPS))
    bounds = np.stack((l/dl,l/dh,u/dl,u/dh))
    lo, hi = outward(bounds.min(0),bounds.max(0))
    a,b = lo*scale+bias,hi*scale+bias
    return outward(np.minimum(a,b),np.maximum(a,b))


def evaluate(data, params):
    a,b=params['read1']; c,d=params['read2']; g,h=params['head']
    competitors=np.delete(np.arange(38),TARGET)
    delta=g[:,[TARGET]]-g[:,competitors]; shift=h[TARGET]-h[competitors]
    act=lambda x:np.maximum(x,0.)
    boxes={k:(v.min(0),v.max(0)) for k,v in data.items()}
    def add(p,q):
        return outward(p[0]+q[0],p[1]+q[1])
    def rel(p):
        return tuple(map(act,p))
    def down(cut):
        if cut=='attention_and_skip':
            box=add(boxes['inputs'],boxes['attention'])
        elif cut!='hidden_and_skip':
            box=boxes[cut]
        idx=CUTS.index(cut)
        if idx <= 1:
            box=norm_box(box,*params['norm1'])
        if idx <= 2:
            skip=box
            box=rel(affine_box(box,*params['ff1']))
        if cut=='hidden_and_skip':
            box=boxes['hidden'];skip=boxes['norm1']
        if idx <= 3:
            box=add(skip,affine_box(box,*params['ff2']))
        if idx <= 4:
            box=norm_box(box,*params['norm2'])
        if idx <= 5:
            box=rel(affine_box(box,a,b))
        if idx <= 6:
            box=rel(affine_box(box,c,d))
        return affine_box(box,delta,shift)
    norm_errors={}
    for i in (1,2):
        k='norm'+str(i)
        error=float(abs(norm(data['resid'+str(i)],*params[k])-data[k]).max())
        assert error<.00003,(k,error)
        norm_errors[k]=error
    rebuilt=act(act(data['norm2']@a+b)@c+d)@g+h
    assert abs(rebuilt-data['logits']).max()<.00003
    actual=data['logits'][:,[TARGET]]-data['logits'][:,competitors]
    assert (actual>0.).all()
    out={}
    for cut in CUTS:
        lower, upper=down(cut)
        assert np.isfinite(lower).all() and np.isfinite(upper).all()
        assert (actual>=lower-.00003).all() and (actual<=upper+.00003).all(),cut
        out[cut]=dict(certified=bool(lower.min()>.0001),lower=lower.tolist(),upper=upper.tolist(),
                      minimum=float(lower.min()),limiting_class=int(competitors[lower.argmin()]))
    return dict(n=len(actual),min_observed=float(actual.min()),norm_errors=norm_errors,
                max_readout_error=float(abs(rebuilt-data['logits']).max()),
                first_certified=next((k for k in CUTS if out[k]['certified']),None),cuts=out,
                active_first_units=np.where(data['relu1'].max(0)>0)[0].tolist())


def main():
    controls()
    for box in ((np.array([-1.,1.]),np.array([1.,3.])),(np.ones(2),np.ones(2))):
        scale=np.array([-2.,.3]); bias=np.array([4.,-.6])
        l,u=norm_box(box,scale,bias)
        grid=np.array(np.meshgrid(*[np.linspace(a,b,11) for a,b in zip(*box)],indexing='ij')).reshape(2,-1).T
        y=norm(grid,scale,bias)
        assert (l<=y).all() and (u>=y).all()
    with np.load(WEIGHTS,allow_pickle=False) as z:
        names=list(z['__names__'])
        def pair(layer, keys=('kernel','bias')):
            return [z[f"{names.index(layer + repr([k]) + '.value'):04d}"].astype('f8') for k in keys]
        root="['transformer_block_list'][1]"
        params={'read1':pair("['dense_1']"),'read2':pair("['dense_2']"),'head':pair("['dense_azimuth']")}
        for i in ('1','2'):
            params['ff'+i]=pair(root+repr(['dense_'+i]))
            params['norm'+i]=pair(root+repr(['layer_norm_'+i]),('scale','bias'))
    states={}
    with np.load(HERE/'cohorts.npz',allow_pickle=False) as z:
        for name in ('circle','arbitrary'):
            states[name]={k.split('_',1)[1]:z[k].astype('f8') for k in z if k.startswith(name+'_')}
            assert len(states[name]['logits'])==512
    states['pooled']={k:np.concatenate([states['circle'][k],states['arbitrary'][k]]) for k in states['circle']}
    results={k:evaluate(v,params) for k,v in states.items()}
    result=dict(registration=sha(HERE/'cohorts-registration.md'),inference_code=sha(HERE/'cohorts.py'),
                verifier=sha(Path(__file__)),readout_verifier=sha(HERE/'verify.py'),checkpoint_sha256=sha(WEIGHTS),
                archived_indices=sha(WEIGHTS.parent/'predictions.npz'),input_array_registry=sha(WEIGHTS.parent/'cpu-equivalence.json'),
                tensors_sha256=sha(HERE/'cohorts.npz'),competitors=np.delete(np.arange(38),TARGET).tolist(),results=results)
    encoded=json.dumps(result,indent=1,allow_nan=False)+'\n'
    path=HERE/'cohorts-result.json'
    if path.exists():
        assert path.read_text()==encoded
    else:
        tmp=path.with_suffix('.pending')
        tmp.write_text(encoded);tmp.replace(path)
    for k,d in results.items():
        print(k,d['first_certified'],{s:round(v['minimum'],5) for s,v in d['cuts'].items()})


if __name__=='__main__':
    main()
