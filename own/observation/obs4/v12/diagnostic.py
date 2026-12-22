"""Retrospective weak-source analysis on previous test material, with frozen weights."""
from v12.infer import all_controls,atomic,torch,np,root,Path,json,sys
import v13.infer as alt
import v12.score as score
from v9.score import refs

def records(job):
    if job=='n01':return [dict(id='n01_N01',room='N01')]
    assert job=='fresh'
    return json.load(open('v11/configs/fresh.json'))

def run(job):
    torch.set_num_threads(1)
    cache=Path('v9' if job=='n01' else 'v11')/'cache'
    for i,r in enumerate(records(job)):
        path=root/'results'/(r['id']+'.npz')
        if path.exists():continue
        d=original(cache/path.name)
        h,trace=all_controls(d,i+13)
        with np.load('v11/results/'+path.name) as z:
            for k in ['nemotron','v11']:
                assert np.array_equal(np.packbits(h[k],axis=-1),z['hyp_'+('route' if k=='v11' else k)])
        atomic(path,**{'hyp_'+k:np.packbits(v,axis=-1) for k,v in h.items()},**trace)
        if i%32==0:print(path,flush=True)
    run_contrast(job,cache)
original=alt.read
def run_contrast(job,cache):
    out,load,read,make=alt.out,alt.load,alt.read,alt.make
    route,rate,value,emit=alt.route,alt.rate,alt.value,alt.emit
    torch.set_num_threads(1)
    for r in records(job):
        name=r['id']+'.npz';file=out/'results'/name
        if file.exists():continue
        d=read(cache/name)
        f=make(d);p=d['p'];i=np.arange(len(p))
        hyp={}
        for tag in ['full13','full42','full73','zero13']:
            m,s=load(tag);t=s['t']
            x=f['x']
            if tag=='zero13':x=x.copy();x[...,74:]=0
            a,u=route(m,x[...,:64],f['logit'],f['valid'],t)
            pred=rate(m,x,f['logit'][:,None])
            arms=np.stack([emit(p,f['slot'],f['valid'],value(pred[:,j]),t) for j in range(2)],1)
            if tag=='full13':
                hyp.update(route=arms[i,a],A=arms[:,0],B=arms[:,1],fixed=arms[:,s['fixed']])
                trace=dict(action_route=a,utility=u,rates=pred,slot=f['slot'],valid=f['valid'])
            elif tag=='zero13':
                hyp.update(zero=arms[i,a],zero_fixed=arms[:,s['fixed']])
            else:
                hyp['route'+tag[-2:]]=arms[i,a];hyp['fixed'+tag[-2:]]=arms[:,s['fixed']]
        with np.load(root/'results'/name) as z:
            hyp['attn']=np.where(z['action_attention'][:,None,None]==1,hyp['B'],hyp['A'])
            for k in ['nemotron','tuned','conditional','route','fixed','v10','v11','acoustic']:
                hyp['v12_'+k if k in ['route','fixed'] else k]=np.unpackbits(z['hyp_'+k],axis=2).astype(bool)
        atomic(file,**{'hyp_'+k:np.packbits(v,axis=2) for k,v in hyp.items()},**trace)
        print(file,flush=True)


def references(job):
    for r in records(job):
        y,mask,ids,w=refs(job,r)
        score.weakframe=lambda *args:w
        yield dict(r,spk=ids),mask,y
if __name__=='__main__':
    if sys.argv[1]=='infer':
        # V13 exports a subset of the controls for these diagnostics (no older fusion table).
        for job in sys.argv[2:]:run(job)
    else:
        score.references=references
        for job in sys.argv[2:]:
            for v in [root,alt.out]:score.score(v/'results',job)
