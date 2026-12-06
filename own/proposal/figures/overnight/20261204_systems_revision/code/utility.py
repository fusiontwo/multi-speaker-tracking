"""Predict failure, net-positive switches and collateral damage separately on held-out detected meetings."""
from shared import *
from policies import make_meetings,data_for_fit,predictor
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
cfg=readj(src(14)/'endpoint_config.json')
def features(d,mode):
    if mode=='voice_margin':return d[['margin']].to_numpy()
    x=predictor(d)
    if mode=='after_request':
        x=np.column_stack([x,d.direction_margin/180,d.direction_nearest/180,d.spatial==d.voice,d.fusion!=d.voice])
    return x
def outcomes(d,kind):
    if kind=='voice failure':return d.voice_bad,d.active
    if kind=='repair':return d.repaired,d.active
    if kind=='damage':return d.damaged,d.active
    if kind=='repair given failure':return d.repaired,d.voice_bad
    return d.damaged,d.active-d.voice_bad
def model(x,y,n,reg):
    def fun(b):
        lin=x@b
        return np.logaddexp(0,lin)@n-y@lin+.5*reg*(b[1:]@b[1:]), x.T@(n*expit(lin)-y)+np.r_[0,reg*b[1:]]
    return minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B').x
def ranking(p,y,n,mi):
    idx=np.argsort(-p,kind='stable');p=p[idx];y=np.asarray(y)[idx];n=np.asarray(n)[idx];mi=mi[idx]
    starts=np.r_[0,1+np.flatnonzero(p[1:]!=p[:-1])]
    def measures(weights):
        w=weights[mi];yp=np.add.reduceat(w*y,starts);nn=np.add.reduceat(w*n,starts);yn=nn-yp;tp=np.cumsum(yp);fp=np.cumsum(yn)
        if not tp[-1] or not fp[-1]:return [np.nan]*4
        return [(yp*np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)).sum()/tp[-1],
                ((tp-yp/2)*yn).sum()/(tp[-1]*fp[-1]),tp[-1]/(tp[-1]+fp[-1]),np.sum(w*(y*(1-p)**2+(n-y)*p**2))/nn.sum()]
    k=int(mi.max())+1;val=measures(np.ones(k));weights=np.random.default_rng(SEED).multinomial(k,np.full(k,1/k),1000)
    bounds=np.nanquantile([measures(w) for w in weights],[.025,.975],axis=0);return val,*bounds
def run():
    f=data_for_fit(make_meetings()['detected'])
    train=f[~f.meeting_id.isin(cfg['development_meetings']+cfg['official_eval_meetings'])]
    dev=f[f.meeting_id.isin(cfg['development_meetings'])];test=f[f.meeting_id.isin(cfg['official_eval_meetings'])]
    mi=np.unique(test.meeting_id.to_numpy(),return_inverse=True)[1]
    rows=[];pred=[];design=[]
    for feat in ['voice_margin','before_request','after_request']:
        tx=features(train,feat);mu=tx.mean(0);sd=tx.std(0);sd[sd<1e-8]=1.
        def prep(d):return np.column_stack([np.ones(len(d)),(features(d,feat)-mu)/sd])
        x=prep(train);dv=prep(dev);ts=prep(test)
        for outcome in ['voice failure','repair','damage','repair given failure','damage given correct']:
            y,n=outcomes(train,outcome);vy,vn=outcomes(dev,outcome);ty,tn=outcomes(test,outcome)
            options=[]
            for reg in [.1,1.,10.]:
                b=model(x,y,n,reg);p=np.clip(expit(dv@b),1e-8,1-1e-8)
                options.append((-(vy@np.log(p)+(vn-vy)@np.log1p(-p))/vn.sum(),reg,b))
            _,reg,b=min(options,key=lambda entry:entry[0]);p=expit(ts@b)
            val,lo,hi=ranking(p,ty,tn,mi);row=dict(features=feat,outcome=outcome,dev_selected_l2=reg,n=len(test),meetings=test.meeting_id.nunique(),positive_seconds=ty.sum(),scored_seconds=tn.sum())
            for j,name in enumerate(['auprc','auroc','prevalence','brier']):row[name],row[name+'_lo'],row[name+'_hi']=val[j],lo[j],hi[j]
            rows.append(row);design.append(dict(features=feat,outcome=outcome,mu=mu.tolist(),sd=sd.tolist(),coef=b.tolist(),penalty=reg))
            pred.append(test[['meeting_id','segment']].assign(features=feat,outcome=outcome,score=p,positive_seconds=ty,scored_seconds=tn))
    pd.concat(pred).to_csv(DATA/'utility_scores.csv.gz',index=False);pd.DataFrame(rows).to_csv(RES/'utility_detection.csv',index=False);writej(RES/'utility_design.json',design)
if __name__=='__main__':run()
