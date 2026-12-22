"""Test the candidate against another registered slot without acquiring a third view."""
from v12.model import proposal,Reference,preview,np,torch,root
from v12.dataset import read,examples,labels,pack,RAW,manifest,atomic
from pathlib import Path
import json,time,sys
out=Path('v13')
def competitor(c,slot):
    k=np.arange(8);anchor=c[:,:, :,6].argmax(-1)
    enrolled=c[...,11]>0
    possible=enrolled&(k!=slot[...,None])&(k!=anchor[...,None])
    score=c[...,13]+.25*c[...,12]+.1*c[...,11]
    win=np.where(possible,score,-np.inf).argmax(-1)
    return win,possible.any(-1)
def detail(x,slot,other,has):
    i=np.arange(len(x))[:,None];j=np.arange(3)
    a=x[i,j,slot];b=x[i,j,other]
    # Compensate for the shrinkage and coherence of the alternative slot.
    contrast=(a-b)*has[...,None]
    return np.concatenate([a[...,[0,1,2,3,4,5,6,7,9,10]],contrast[...,[0,6,7,9,10]]],-1)
def make(d):
    c=d['common'];slot,valid,logit,pre=preview(Reference(),d['p'],c,d['scout'])
    other,has=competitor(c,slot)
    fine=np.stack([detail(d['space'][:,j],slot,other,has) for j in range(2)],1)
    return dict(slot=slot,valid=valid,logit=logit,x=np.concatenate([pre,fine],-1))
def cache():
    import v12.dataset as src
    src.make=make
    for part in ['dev','syn_dev','syn_train','train','aishell']:
        f=out/'cache'/('fit_'+part+'.npz')
        if f.exists():continue
        t=time.time()
        d=pack(list(src.gen(part)))
        with np.load(root/'cache'/f.name) as z:
            for k in ['valid','logit','y']:assert np.array_equal(z[k],d[k])
            assert np.array_equal(z['x'][...,:64],d['x'][...,:64])
        atomic(f,**d);print(part,len(d['y']),time.time()-t,flush=True)
def fit():
    import v12.fit as fit
    torch.set_num_threads(3)
    fit.root=out
    data=fit.trainset();dev=[fit.prepared(k) for k in ['dev','syn_dev','aishell']]
    for name in ['full13','full42','full73']:fit.fit(name,data,dev)
    x,l,w,y=data
    x[...,74:]=0
    for d in dev:d['x'][...,74:]=0
    fit.fit('zero13',data,dev)
if __name__=='__main__':cache();fit()
