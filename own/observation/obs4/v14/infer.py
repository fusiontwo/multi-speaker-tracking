"""Blind recording-level matched interventions, and a bounded, single-group PCM adapter."""
from v14.model import *
from v9.features import History,preview as scout,detailed,spatial
from v9.live import rounded
from v9.attention import Attention,select
from v12.spatial import records as recs
from v12.dataset import read,atomic
from functools import lru_cache
import json,sys
@lru_cache(None)
def pair(seed,ablate):
    core,s=old.load('full'+str(seed))
    extra,t=load(('acoustic' if ablate else 'full')+str(seed))
    return [(core,s['t']),(extra,t)]
def plan(p,c,s,state,models):
    # One update for the current block, in both counterfactual branches the initial state is identical.
    a=base.preview(state[0],p,c,s)
    b=preview(state[1],p,c,s)
    assert not (a[1]&b[1]).any()
    effects=[route(m,f,l,v,t)[1] for (_,v,l,f),(m,t) in zip([a,b],models)]
    utility=combine(*effects)
    return (a,b),effects,utility.argmax(1),utility
def decode(p,c,x,facts,models):
    results=[]
    for (slot,v,l,pre),(m,t) in zip(facts,models):
        fine=detail(x,slot,*competitor(c,slot))
        r=rate(m,np.concatenate((pre,fine),-1),l)
        results.append((emit(p,slot,v,value(r),t),r))
    (h0,r0),(h1,r1)=results
    # The two hypotheses never compete on a frame.
    s,v,l,_=facts[0];u,w,_,_=facts[1]
    is_single=((p>=.5).sum(-1)==1).reshape(v.shape)
    which=np.where(is_single,s[...,None],u[...,None])
    return h0|h1,h0,h1,which,v|w,np.where(is_single[...,None],r0,r1)

class Step:
    def __init__(self):
        self.models=pair(13,False);self.reset()
    def reset(self):
        self.hist=History();self.ref=[Reference(),Reference()]
    def run(self,x,p,h,act,mid,az):
        assert len(x)==1
        z,mom,stats=scout(x)
        c,mem,top,s=self.hist.common(p,h,act,mid,az,mom,stats)
        c=rounded(c)
        facts,_,a,u=plan(p,c,rounded(s),self.ref,self.models)
        j=int(a[0])
        fine=rounded(spatial(detailed(x,z,j),mem[:,j],top))
        f=[(*r[:3],r[3][:,j]) for r in facts]
        hyp,_,_,slot,valid,r=decode(p,c,fine,f,self.models)
        return dict(activity=hyp,slot=slot,valid=valid,correct=r[...,0],excess=r[...,1],action=a,utility=u)

def paired(d,seed=13,ablate=False):
    p=d['p'];c=d['common']
    models=pair(seed,ablate)
    facts,e,a,u=plan(p,c,d['scout'],[Reference(),Reference()],models)
    def one(j):
        f=[(*r[:3],r[3][:,j]) for r in facts]
        return decode(p,c,d['space'][:,j],f,models)
    h,b,r,slot,v,probs=[np.stack(rows,1) for rows in zip(one(0),one(1))]
    i=np.arange(len(p))
    oldaction=e[0].argmax(1)
    trace=dict(slot=slot[:,0],valid=v[:,0],action_route=a,utility=u,rates=probs)
    hyp=dict(route=h[i,a],fixed=h[:,0],A=h[:,0],B=h[:,1],v13=b[i,oldaction],v13_same=b[i,a],
        reserve=r[i,a],unchanged_policy=h[i,oldaction],silence_only=np.where(((p>=.5).sum(2)==0)[...,None],h[i,a],b[i,a]),
        multiple_only=np.where(((p>=.5).sum(2)>1)[...,None],h[i,a],b[i,a]))
    return hyp,trace
def records(job):
    if job=='ov30':return json.load(open(root/'ov30/ov30.json'))
    return recs(job)
def infer(job):
    torch.set_num_threads(1)
    alt=Attention()
    alt.load_state_dict(torch.load('v9/ckpt/attn.pt',map_location='cpu',weights_only=False)['state'])
    for j,r in enumerate(records(job)):
        path=root/'results'/(r['id']+'.npz')
        if path.exists():continue
        d=read((root if job=='ov30' else Path('v12'))/'cache'/path.name)
        h,tr=paired(d)
        p=d['p']
        if job!='ov30':
            with np.load(Path('v13/results')/path.name) as z:assert np.array_equal(z['hyp_route'],np.packbits(h['v13'],axis=-1))
        h.update(nemotron=p>=.5,tuned=p>=.36)
        h['attn']=np.where(select(alt,d)[:,None,None],h['B'],h['A'])
        h['random']=np.where(np.random.default_rng(101+j).integers(0,2,(len(p),1,1)),h['B'],h['A'])
        for seed in (42,73):
            rep=paired(d,seed)[0]
            for k in ('route','fixed','v13'):h[k+str(seed)]=rep[k]
        h['acoustic_reserve']=paired(d,13,True)[0]['route']
        assert (h['route']>=h['nemotron']).all()
        atomic(path,**{'hyp_'+k:np.packbits(q,axis=-1) for k,q in h.items()},**tr)
        print(path,flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:infer(job)
