"""Blind decision replay. No reference readers. Online use Step, not all_controls."""
from functools import lru_cache
import sys,json
import v9.model as older
from v12.model import *
from v9.features import History,block
from v9.live import rounded
from data.scenes import atomic
from v11.decide import policy
from v9.attention import Attention,select
from v12.spatial import chunks,records,array

class Step:
    def __init__(self,tag='full13',fixed=None):
        self.m,self.sel=load(tag);self.fixed=fixed;self.reset()
    def reset(self):
        self.hist=History();self.ref=Reference()
    def run(self,x,p,h,act,mid,az):
        assert len(x)==1
        original=self.hist.common
        # Same cheap operations as feature extraction; only the chosen group reaches detailed().
        from v9.features import preview as fft_preview,detailed,spatial
        z,mom,stats=fft_preview(x)
        c,mem,top,s=original(p,h,act,mid,az,mom,stats)
        slot,valid,logit,pre=preview(self.ref,p,rounded(c),rounded(s))
        t=self.sel['t']
        a,score=route(self.m,pre,logit,valid,t)
        if self.fixed is not None:a[:]=self.fixed
        j=int(a[0])
        fine=spatial(detailed(x,z,j),mem[:,j],top)
        cond=np.concatenate([pre[:,j],detail(rounded(fine),slot)],-1)
        r=rate(self.m,cond,logit)
        out=emit(p,slot,valid,value(r),t)
        return dict(activity=out,slot=slot,correct=r[...,0],excess=r[...,1],action=a,utility=score)

def old_table(d):
    p=d['p'];k=np.arange(len(p));out={}
    older.base=Path('v10')
    m,sel=older.load('all13');a=older.load('route13')[0].choose(d['scout'])[0]
    out['v10']=older.emit(p,older.predict(m,d['common'],d['space'][k,a],p),sel['threshold'])
    older.base=Path('v9')
    a,g,*_=policy(13).choose(d['scout'])
    out['v11']=p>=.5
    for j,tag in enumerate(['raw13','all13']):
        idx=k[(a%2==j)&g]
        if not len(idx):continue
        m,sel=older.load(tag)
        q=older.predict(m,d['common'][idx],d['space'][idx,a[idx]//2],p[idx])
        out['v11'][idx]=older.emit(p[idx],q,sel['threshold'])
    return out

def legacy(row):
    from models.policy import State,chosen,decide,load_policy,spatial,load_head,posterior,corrected
    from models.scout import scout
    from models.spatial import observe
    from models.recovery import Memory,encode
    from v9.cache import pack
    key=root/'cache'/row['id']
    with np.load(str(key)+'_ac.npz') as a,np.load(str(key)+'_pc.npz') as z:
        vals=[a['p'].reshape(-1,24,8),a['h'].astype('f'),a['activity'].astype('f'),z['mid'].astype('f'),z['az'].astype('f')]
    n=0;memory=Memory();hist=State();out=[]
    router,floor=load_policy('m5_13')
    for x in chunks(row):
        p,h,act,mid,az=[v[n:n+len(x)] for v in vals]
        xyz=array(x.shape[-1])
        com=hist.common(p,h,act,az,mid,scout(x))
        a=decide(router,com['obs'],floor=floor)[0]
        hyp={'m5':chosen(x,xyz,com,a)[0]}
        obs=observe(x,xyz,dist=.30 if len(xyz)==16 else 2)
        glob,slot,_=encode(p,h,act,mid,az,obs.astype('f2'),spatial(False),memory)
        for tag in ['late','concat','attention','full','efficient']:
            model,t=load_head(tag+'_13')
            hyp[tag]=corrected(p,posterior(model,glob,slot,p),t)
        n+=len(x);out.append(hyp)
    assert n==len(vals[0])
    return pack(out)

def all_controls(d,seed=13):
    f=make(d);p=d['p'];x=f['x'];valid=f['valid'];slot=f['slot'];l=f['logit'];k=np.arange(len(p))
    def decide(tag):
        m,sel=load(tag);t=sel['t']
        a,u=route(m,x[...,:64],l,valid,t)
        r=rate(m,x,l[:,None])
        arms=np.stack([emit(p,slot,valid,value(r[:,j]),t) for j in range(2)],1)
        return arms,a,u,r,sel
    hyp=dict(nemotron=p>=.5,tuned=p>=.36,conditional=older.emit(p,p,.38))
    hyp['tuned_dev']=emit(p,slot,valid,1/(1+np.exp(-l)),json.load(open(root/'configs/posterior.json'))['t'])
    arms,a,u,r,s=decide('full13')
    hyp.update(route=arms[k,a],A=arms[:,0],B=arms[:,1],fixed=arms[:,s['fixed']])
    sel=Attention()
    sel.load_state_dict(torch.load('v9/ckpt/attn.pt',map_location='cpu',weights_only=False)['state'])
    attn=select(sel,d)
    hyp['attn']=arms[k,attn]
    hyp['energy']=arms[k,d['scout'][:,:,60].argmax(1)]
    hyp['coherence']=arms[k,d['scout'][:,:,61].argmax(1)]
    hyp['random']=arms[k,np.random.default_rng(seed).integers(0,2,len(p))]
    for tag in ['acoustic','no_reference','no_projection','no_pair','no_phase','no_history']:
        a2,j,_,_,s2=decide(tag+'13')
        hyp[tag]=a2[k,j]
        hyp[tag+'_fixed']=a2[:,s['fixed']]
    for rep in ['42','73']:
        a2,j,_,_,s2=decide('full'+rep)
        hyp['route'+rep]=a2[k,j]
        hyp['fixed'+rep]=a2[:,s2['fixed']]
    hyp.update(old_table(d))
    return hyp,dict(action_route=a,utility=u,rates=r.astype('f2'),slot=slot.astype('u1'),valid=valid,action_attention=attn)
def run(job):
    torch.set_num_threads(1)
    for i,r in enumerate(records(job)):
        f=root/'results'/(r['id']+'.npz')
        if f.exists():continue
        with np.load(root/'cache'/(r['id']+'.npz')) as z:
            assert set(z.files)=={'common','p','space','scout'}
            d={k:z[k].astype('f') for k in z.files}
        hyp,trace=all_controls(d,i+13)
        hyp.update(legacy(r))
        assert all(a.shape==d['p'].shape for a in hyp.values())
        atomic(f,**{'hyp_'+k:np.packbits(h,axis=-1) for k,h in hyp.items()},**trace)
        print(job,r['id'],len(d['p']),flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:run(job)
