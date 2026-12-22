"""Fit one risk predictor per variant and choose thresholds on validation only."""
from v12.model import *
from v9.cache import pack
import sys,time,json,math
from torch.nn import functional as F
def prepared(part):
    with np.load(root/'cache'/('fit_'+part+'.npz')) as f:
        return {k:f[k] for k in f.files}
def trainset():
    d=pack([prepared('train'),prepared('syn_train')])
    select=d['valid'].any(2)
    return (torch.tensor(d['x'].transpose(0,2,1,3)[select],dtype=torch.float32),
            torch.tensor(d['logit'][select],dtype=torch.float32),
            torch.tensor(d['valid'][select],dtype=torch.float32),
            torch.tensor(d['y'][select],dtype=torch.float32))
def rates(m,d):
    fields=[(d['x'][i:i+4096].astype('f'),d['logit'][i:i+4096,None]) for i in range(0,len(d['x']),4096)]
    return [np.concatenate([rate(m,x,l,coarse) for x,l in fields]) for coarse in [True,False]]
def grid(d,q):
    hit,extra,exact=np.moveaxis(d['y'].astype('f'),-1,0)
    util=hit-.35*(1-hit)-.65*extra-.25*exact
    good=d['valid']
    j=np.minimum(200,np.maximum(0,np.floor(q[good]*100+100).astype('i')))
    def counts(v):
        return np.bincount(j,weights=v[good],minlength=202)[::-1].cumsum()[::-1]/(len(q)*24)
    return np.stack([counts(z) for z in [util,hit,1-hit,exact,extra]],-1)
def select_domain(gs):
    # One threshold shared across all recordings. Not tuned on either new test.
    g=np.stack(gs,1)
    score=.6*g[:,:,0].min(1)+.4*g[:,:,0].mean(1)
    score[(g[:,:,3].max(1)>.003)|(np.arange(len(g))<100)]=-1
    k=int(np.argmax(score))
    return dict(t=(k-100)/100,score=float(score[k]),dev=g[k].tolist())
def evaluate(m,dev):
    vals=[rates(m,d) for d in dev];grids=[]
    for d,(_,r) in zip(dev,vals):
        grids.append(np.stack([grid(d,value(r[:,j])) for j in range(2)]))
    sel=select_domain([g.mean(0) for g in grids])
    k=round(sel['t']*100)+100
    sel['fixed']=int(np.stack([g[:,k,0] for g in grids]).mean(0).argmax())
    return sel
def fit(tag,data,dev,epochs=9):
    torch.manual_seed(int(tag[-2:]))
    x,l,w,y=data
    n=len(x);m=Risk(tag[:-2])
    optimizer=torch.optim.AdamW(m.parameters(),lr=.0025)
    p=root/'ckpt'/('resume_'+tag+'.pt')
    hist=[];best=-np.inf
    if p.exists():
        s=torch.load(p,map_location='cpu',weights_only=False)
        m.load_state_dict(s['state']);optimizer.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['rng']);hist=s['history'];best=max(r['score'] for r in hist)
    else:
        m.mean.copy_(x.mean((0,1)));m.scale.copy_(x.std((0,1)).clamp(min=.005))
    start=time.monotonic()
    for epoch in range(len(hist),epochs):
        losses=[];m.train()
        for ix in torch.randperm(n).split(4096):
            target=y[ix,None,:,:2].expand(-1,2,-1,-1)
            mask=w[ix,None,:,None]
            z=m(x[ix],l[ix,None])
            v=m(x[ix],l[ix,None],True)
            def bce(logits):return (F.binary_cross_entropy_with_logits(logits,target,reduction='none')*mask).sum()/mask.sum().clamp_min(1)/4
            # Matched targets for the preview: relative value of accepting the
            # fine group at a fixed positive utility, stop-gradient on teacher.
            truth=target[...,0]-.35*(1-target[...,0])-.65*target[...,1]-.25*y[ix,None,:,2]
            u=(truth*(value(z.detach().sigmoid())>0)*mask[...,0]).mean(2)
            forecast=(value(v.sigmoid()).relu()*mask[...,0]).mean(2)
            relative=(forecast[:,0]-forecast[:,1])-(u[:,0]-u[:,1])
            ranking=(relative.square()*(1+6*(u[:,0]-u[:,1]).abs())).mean()
            a=bce(z);b=bce(v)
            loss=a+.35*b+(0 if tag.startswith('no_pair') or epoch==0 else .35)*ranking
            optimizer.zero_grad();loss.backward()
            grad=nn.utils.clip_grad_norm_(m.parameters(),3,error_if_nonfinite=True)
            optimizer.step()
            losses.append([a.item(),b.item(),ranking.item()])
        m.eval();s=evaluate(m,dev)
        row=dict(**s,epoch=epoch,loss=np.mean(losses,0).tolist(),grad=float(grad),seconds=time.monotonic()-start)
        hist.append(row)
        print(tag,epoch,round(s['score'],7),s['t'],s['fixed'],round(row['seconds'],2),flush=True)
        if s['score']>best:
            best=s['score']
            torch.save(dict(state=m.state_dict(),selection=row),root/'ckpt'/(tag+'.pt'))
        torch.save(dict(state=m.state_dict(),optimizer=optimizer.state_dict(),history=hist,rng=torch.get_rng_state()),p.with_suffix('.partial'))
        p.with_suffix('.partial').replace(p)
    (root/'logs'/(tag+'.json')).write_text(json.dumps(hist,indent=2))
if __name__=='__main__':
    torch.set_num_threads(3)
    data=trainset();dev=[prepared(k) for k in ['dev','syn_dev','aishell']]
    print([list(v.shape) for v in data],flush=True)
    direct=select_domain([grid(d,1/(1+np.exp(-d['logit']))) for d in dev])
    (root/'configs'/'posterior.json').write_text(json.dumps(direct,indent=2))
    for tag in sys.argv[1:]:fit(tag,data,dev)
