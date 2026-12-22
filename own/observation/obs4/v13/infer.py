"""Four prespecified paired stress tests. Never uses reference activity."""
from v13.contrast import *
from v12.model import Risk,route,rate,value,emit
from v12.spatial import records
def load(tag):
    ck=torch.load(out/'ckpt'/(tag+'.pt'),map_location='cpu',weights_only=False)
    m=Risk();m.load_state_dict(ck['state'])
    return m.eval(),ck['selection']
def run(job):
    torch.set_num_threads(1)
    for r in records(job):
        name=r['id']+'.npz';file=out/'results'/name
        if file.exists():continue
        d=read(root/'cache'/name)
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
            for k in ['nemotron','tuned','conditional','route','fixed','v10','v11','acoustic','late','concat','attention']:
                hyp['v12_'+k if k in ['route','fixed'] else k]=np.unpackbits(z['hyp_'+k],axis=2).astype(bool)
        atomic(file,**{'hyp_'+k:np.packbits(v,axis=2) for k,v in hyp.items()},**trace)
        print(file,flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:run(job)
