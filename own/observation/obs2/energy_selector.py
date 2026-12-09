"""Exploratory cheap 16-envelope selector, with forward development validation."""
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import experiment as e
import evaluate as v


def envelope(raw):
    log=np.log(np.maximum(raw,1e-20))
    return np.c_[log-log.mean(axis=1,keepdims=True),log.mean(axis=1)]


def fit(x,hits,train,alpha,count,export=False):
    order=np.argsort(-hits[:,train].mean(axis=1),kind='stable')[:count]
    scaler=StandardScaler().fit(x[train])
    model=Ridge(alpha=alpha).fit(scaler.transform(x[train]),hits[order][:,train].T)
    if export:
        np.savez(v.RT/'envelope_model.npz',candidate_ids=order,mean=scaler.mean_,scale=scaler.scale_,
                 coefficients=model.coef_,intercept=model.intercept_,alpha=alpha)
    def choose(xx):
        return order[model.predict(scaler.transform(xx)).reshape(len(xx),len(order)).argmax(axis=1)]
    return choose


def run():
    cs,z=v.load(4,['joint']);pred=z['joint'];hit=pred==v.GT
    x=envelope(np.load(e.CACHE/'rms.npy'))
    sub=v.T<=1080
    validation=(v.T-e.m.BACK/e.m.FS>1080)&v.TRAIN
    candidates=[]
    for count in [8,32,128]:
        for alpha in [10,100,500]:
            choose=fit(x,hit,sub,alpha,count)
            ids=choose(x[validation])
            candidates.append(dict(count=count,alpha=alpha,dev_accuracy=hit[ids,v.W[validation]].mean()))
    v.save_csv(candidates,'envelope_dev.csv')
    best=max(candidates,key=lambda r:r['dev_accuracy'])
    choose=fit(x,hit,v.TRAIN,best['alpha'],best['count'],export=True)
    ids=choose(x)
    rows=v.policy_stats(4,'joint','envelope_ridge',pred[ids,v.W],v.FULL['joint']==v.GT)
    v.save_csv(rows,'envelope_metrics.csv')
    # Fresh inference on the independent capture; train only on A1 development.
    rep=e.OUT/'repeat'
    raw=np.memmap(rep/'pcm.s32le',dtype='<i4',mode='r').reshape(-1,16)
    align=pd.read_csv(rep/'alignment.csv')
    b1_rms=np.stack([np.mean((raw[t-e.m.BACK:t-e.m.END_GAP].astype(float)/2**31)**2,axis=0) for t in align.b1_frame])
    b1_pred=np.concatenate([np.load(rep/f'joint-{i:04}.npz')['joint'] for i in range(0,len(cs),16)])
    lookup={v.bitmask(c):i for i,c in enumerate(cs)}
    dev=hit[:,v.TRAIN].mean(axis=1).argmax()
    out=[]
    for name,choices in [('fixed',np.full(v.N,dev)),('transfer_envelope',ids),
                         ('fresh_envelope',choose(envelope(b1_rms))),
                         ('fresh_energy',[lookup[v.bitmask(c)] for c in np.argsort(-b1_rms,axis=1)[:,:4]])]:
        g=v.TEST&align.aligned_pair_ok.to_numpy()
        out.append(dict(policy=name,n=g.sum(),both=(b1_pred[choices,v.W][g]==v.GT[g]).mean()))
    v.save_csv(out,'repeat_deployed.csv')
    out=pd.DataFrame(dict(end_frame=e.D.end_frame,subset_mask=[v.bitmask(cs[i]) for i in ids],hit=hit[ids,v.W]))
    out.to_csv(v.RT/'envelope_windows.csv',index=False)
    # Extra online benchmark under same scoring routine, memory-mapped data and one BLAS thread.
    w=e.waves();cal=np.load(e.CACHE/'cal.npy')
    models={}
    for id in set(ids[v.TEST]):
        c=cs[id]
        u=np.linalg.eigh(cal[:,:,c,:][:,:,:,c])[1][...,-1].transpose(1,2,0)
        a,b=u[:,:,e.P[:,0]],u[:,:,e.P[:,1]]
        residual=b-a*(a.conj()*b).sum(axis=1)[:,None,:]
        models[id]=(u.conj(),(residual/np.linalg.norm(residual,axis=1)[:,None,:]).conj())
    rows=[]
    for i in v.W[v.TEST][::3]:
        t=e.D.end_frame[i]
        start=time.perf_counter_ns()
        rms=np.array([np.mean((ch[t-e.m.BACK:t-e.m.END_GAP].astype(float)/2**31)**2) for ch in w])
        id=choose(envelope(rms[None]))[0]
        mid=time.perf_counter_ns()
        X=e.m.spectrum([w[j] for j in cs[id]],t-e.m.BACK,e.m.CONTEXT).transpose(1,0,2)
        u,r=models[id]
        q=(abs(X@u)**2).sum(axis=(0,1))
        choice=(q[e.P[:,0]]+(abs(X@r)**2).sum(axis=(0,1))).argmax()
        stop=time.perf_counter_ns()
        assert choice==pred[id,i]
        rows.append(dict(end_frame=t,selection_ms=(mid-start)/1e6,total_ms=(stop-start)/1e6))
    v.save_csv(rows,'envelope_timing.csv')
    block=np.floor(v.T[v.TEST]/60)
    delta=hit[ids,v.W][v.TEST].astype(int)-hit[dev,v.TEST].astype(int)
    u=np.unique(block)
    picks=np.random.default_rng(81).integers(0,len(u),(3000,len(u)))
    sums=np.array([delta[block==b].sum() for b in u])
    ns=np.array([(block==b).sum() for b in u])
    lo,hi=np.quantile(sums[picks].sum(axis=1)/ns[picks].sum(axis=1),[.025,.975])
    v.save_csv([dict(delta=delta.mean(),lo=lo,hi=hi,n_minutes=len(u))],'envelope_bootstrap.csv')
    # Real timing of holding a selection on the sparse evaluation schedule.
    held=[]
    for hold in [0,.25,.5,1,2,5]:
        prev=None; previous_id=None; changes=decisions=correct=0
        costs=[]
        for i in v.W[v.TEST]:
            t=e.D.end_frame[i]
            b=i if not hold else int(np.floor(v.T[i]/hold))
            start=time.perf_counter_ns()
            if prev!=b:
                raw_power=np.array([np.mean((ch[t-e.m.BACK:t-e.m.END_GAP].astype(float)/2**31)**2) for ch in w])
                id=choose(envelope(raw_power[None]))[0]
                decisions+=1
                changes+=int(previous_id is not None and previous_id!=id)
                prev,previous_id=b,id
            X=e.m.spectrum([w[j] for j in cs[id]],t-e.m.BACK,e.m.CONTEXT).transpose(1,0,2)
            u,r=models[id]
            q=(abs(X@u)**2).sum(axis=(0,1))
            choice=(q[e.P[:,0]]+(abs(X@r)**2).sum(axis=(0,1))).argmax()
            costs.append((time.perf_counter_ns()-start)/1e6)
            assert choice==pred[id,i]
            correct+=choice==v.GT[i]
        held.append(dict(hold_s=hold,decisions=decisions,switches=changes,both=correct/v.TEST.sum(),
                         mean_ms=np.mean(costs),median_ms=np.median(costs),p90_ms=np.quantile(costs,.9)))
    v.save_csv(held,'envelope_hold_cost.csv')
    print(best,'test',hit[ids,v.W][v.TEST].mean(), 'test windows',v.TEST.sum(),flush=True)


if __name__=='__main__':run()
