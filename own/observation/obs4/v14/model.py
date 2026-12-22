"""One group decision for two disjoint sets of time indices."""
from v12.model import Reference,route,rate,emit,value,np,torch,Risk,Q,Path
from v13.contrast import detail,competitor
from v12 import model as base
from v13 import infer as old
root=Path('v14')

def reserve(p,c):
    v=p.reshape(-1,3,8,8);active=v>=.5
    count=active.sum(-1);support=count!=1
    slot=np.where(support[...,None]&~active,v,-1).max(2).argmax(2)
    x=c[np.arange(len(p))[:,None],Q,slot].copy()
    x[...,4]=(count==0).mean(2)
    x[...,5]=count.mean(2)
    x[...,8]=(count>1).mean(2)
    values=np.take_along_axis(v,slot[...,None,None],axis=3)[...,0]
    return slot,x,values,support&(values<.5)
def preview(state,p,c,s):
    slot,x,values,valid=reserve(p,c)
    z=state.before(p,s)
    # Rank-indexed speaker pattern from the 3 highest posterior slots.
    rank=np.argsort(np.argsort(-p.mean(1),1),1)
    rank=np.take_along_axis(rank,slot,1)
    templ=s[:,:,64:].reshape(len(p),2,3,12)
    co=templ[np.arange(len(s))[:,None,None],np.arange(2)[None,:,None],np.minimum(rank[:,None],2)]
    co*=rank[:,None,:,None]<3
    def extend(v):return np.broadcast_to(v,(len(p),2,3,v.shape[-1]))
    pre=np.concatenate((extend(x[:,None]),extend(s[:,:,None,60:76]),co,extend(z[:,:,None])),3)
    logit=np.log(np.maximum(values,1e-6)/np.maximum(1-values,1e-6))
    return slot,valid,logit,pre
def make(d):
    c=d['common'];slot,valid,l,pre=preview(Reference(),d['p'],c,d['scout'])
    other,has=competitor(c,slot)
    fine=np.stack([detail(d['space'][:,j],slot,other,has) for j in range(2)],1)
    return dict(slot=slot,valid=valid,logit=l,x=np.concatenate([pre,fine],-1))

def load(tag):
    ck=torch.load(root/'ckpt'/(tag+'.pt'),map_location='cpu',weights_only=False)
    m=Risk();m.load_state_dict(ck['state'])
    return m.eval(),ck['selection']['t']
def combine(a,b):
    # Both experts share one four-channel spatial pass. Summation covers disjoint times.
    return a+b
