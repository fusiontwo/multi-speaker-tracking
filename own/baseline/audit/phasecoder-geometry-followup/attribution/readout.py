"""Head decomposition, fixed-input interventions and matched optimization in equivalent affine coordinates."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp, softmax

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import CHECKPOINT, HERE, R, RECORD

AZ=R.grids()[0]
CONDITIONS=('correct','coords_exchange','audio_exchange','both_exchange','joint_permute','mono_repeated','deranged')


def error(a,b):
    return np.abs((a-b+180)%360-180)


def hist(x,k):
    return np.bincount(x,minlength=k).tolist()


def scores(l,y,truth):
    full=l.argmax(1)
    forced=l[:,:37].argmax(1)
    e=error(AZ[forced],truth)
    hit=(e<=10)&(full!=37)
    emitted=full!=37
    nll=logsumexp(l.astype('f8'),axis=1)-l[np.arange(len(l)),y]
    return dict(n=len(y),hits=int(hit.sum()),acc10_pct=100*hit.mean(),forced_hits=int((e<=10).sum()),
                mae_deg=e.mean(),num_classes=len(np.unique(full)),full_hist=hist(full,38),abstentions=int((~emitted).sum()),
                emitted_mae=e[emitted].mean() if emitted.any() else None,nll_nats=nll.mean(),top1_accuracy=(full==y).mean())


def changed(l,baseline):
    p=softmax(l.astype('f8'),axis=1)
    q=softmax(baseline.astype('f8'),axis=1)
    return dict(winner_changes=int((l.argmax(1)!=baseline.argmax(1)).sum()),
                mean_posterior_TV=np.abs(p-q).sum(1).mean()/2,
                mean_max_abs_logit_change=float(np.abs(l-baseline).max(1).mean()))


def fit(h,y,W,b,mean,scale,orders):
    # Equivalent parameterization: h W + b = ((h - mean) / scale) V + c.
    z=(h-mean)/scale
    V=W*scale[:,None]
    c=b+mean@W
    np.testing.assert_allclose(z@V+c,h@W+b,rtol=1e-10,atol=1e-10)
    first=[np.zeros_like(V),np.zeros_like(c)]
    second=[np.zeros_like(V),np.zeros_like(c)]
    for step,idx in enumerate(orders,1):
        batch=z[idx]
        g=softmax(batch@V+c,axis=1)
        g[np.arange(len(idx)),y[idx]]-=1
        g/=len(idx)
        for i,(p,grad) in enumerate(zip([V,c],[batch.T@g,g.sum(0)])):
            first[i]=.9*first[i]+.1*grad
            second[i]=.999*second[i]+.001*grad**2
            p-=1e-3*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
    folded=V/scale[:,None]
    return folded.astype('f4'),(c-mean@folded).astype('f4'),V,c


def bootstrap(l,r,truth,utt):
    def hits(v):
        full=v.argmax(1)
        return (full!=37)&(error(AZ[v[:,:37].argmax(1)],truth)<=10)
    left,right=hits(l),hits(r)
    groups,idx=np.unique(utt,return_inverse=True)
    n=np.bincount(idx)
    diff=np.bincount(idx,weights=left.astype(int)-right.astype(int))
    samples=np.random.default_rng(2406).integers(len(groups),size=(2000,len(groups)))
    pct=100*diff[samples].sum(1)/n[samples].sum(1)
    return dict(gained=int((left&~right).sum()),lost=int((~left&right).sum()),
                delta_pp=100*(left.mean()-right.mean()),ci95_pp=np.percentile(pct,[2.5,97.5]).tolist(),
                utterances=len(groups))


def main():
    started=time.monotonic()
    counts=json.loads((HERE/'counts.json').read_text())
    features=json.loads((HERE/'features.json').read_text())
    assert features['file_sha256']==R.tb.sha256(HERE/'features.npz') and features['params_digest']==RECORD['params_digest']
    with np.load(HERE/'features.npz') as f:
        x={k:f[k] for k in f.files}
    with np.load(CHECKPOINT) as ck:
        tree={name:ck[f'{i:04d}'] for i,name in enumerate(ck['__names__'])}
    y=x['train__labels'][:,0]
    histfile=np.load(HERE/'train-histograms.npz')['azimuth_by_batch']
    np.testing.assert_array_equal(histfile[:32],np.stack([np.bincount(v,minlength=38) for v in y.reshape(32,128)]))
    h=x['train__h'].astype('f8')
    mu=h.mean(0)
    centered=h-mu
    sd=h.std(0)
    fitting=np.maximum(sd,1e-6)
    n=len(x['test_truth'])
    ytest=x['test_labels'][:,0]
    truth=x['test_truth']
    output=dict(frozen={},prior={},attribution={},optimizer={},variant={},pairwise={})
    for key,col,head,frequency in [('az',0,'azimuth',counts['azimuth']['counts']),('el',1,'elevation',counts['elevation']),
                                  ('dist',2,'dist',counts['range'])]:
        W=tree[f"['dense_{head}']['kernel'].value"]
        b=tree[f"['dense_{head}']['bias'].value"]
        q=(np.array(frequency)+1)/(sum(frequency)+len(frequency))
        labels=x['test_labels'][:,col]
        l=x['circle__correct__'+key]
        body=mu@W
        constant=body+b
        centered_term=(x['circle__correct__h'].astype('f8')-mu)@W
        np.testing.assert_allclose(l,constant+centered_term,rtol=2e-5,atol=1e-5)
        p=softmax(l.astype('f8'),axis=1).mean(0)
        actual=logsumexp(l.astype('f8'),axis=1)-l[np.arange(n),labels]
        output['prior'][key]=dict(empirical_counts=frequency,mean_probability=p.tolist(),
                    empirical_mode=int(np.argmax(frequency)),bias_only=int(b.argmax()),mean_body_only=int(body.argmax()),
                    bias_plus_mean_body=int(constant.argmax()),actual=hist(l.argmax(1),len(b)),
                    empirical_nll=-np.log(q[labels]).mean(),actual_nll=actual.mean(),
                    constant_nll=(logsumexp(constant)-constant[labels]).mean(),TV_prior_to_mean=.5*np.abs(p-q).sum())
        if key=='az':
            top,runner=np.argsort(-constant)[:2]
            gap=lambda v:v[...,top]-v[...,runner]
            output['attribution'].update(top=int(top),runner_up=int(runner),literal_bias=b.tolist(),
                    train_mean_body_logits=body.tolist(),constant_margin=gap(constant),bias_margin=float(gap(b)),
                    mean_body_margin=gap(body),input_margin_range=[gap(centered_term).min(),gap(centered_term).max()],
                    input_margin_mean_abs=np.abs(gap(centered_term)).mean(),mean_embedding_norm=np.linalg.norm(mu),
                    sample_deviation_rms_norm=np.sqrt((centered**2).sum(1).mean()),
                    max_sd=sd.max(),median_sd=np.median(sd),positive_sd=int((sd>0).sum()),
                    dimensions_under_floor=int((sd<1e-6).sum()),sample_deviation_only=scores(centered_term,ytest,truth),
                    bias_only=scores(np.broadcast_to(b,l.shape),ytest,truth),
                    no_bias=scores(x['circle__correct__h']@W,ytest,truth),
                    constant_only=scores(np.broadcast_to(constant,l.shape),ytest,truth))
    W=tree["['dense_azimuth']['kernel'].value"].astype('f8')
    b=tree["['dense_azimuth']['bias'].value"].astype('f8')
    grad=softmax(x['train__az'].astype('f8'),axis=1)
    grad[np.arange(len(y)),y]-=1
    gradients=[]
    for k in range(0,len(y),128):
        ix=slice(k,k+128)
        g=grad[ix]/128
        common=np.outer(mu,g.sum(0))
        sample=centered[ix].T@g
        gradients.append([np.linalg.norm(common),np.linalg.norm(sample),np.linalg.norm((centered[ix]/fitting).T@g)])
    output['optimizer']['median_initial_kernel_gradient_norm_32_batches']=dict(zip(
        ('common_embedding','sample_dependent','sample_dependent_scaled'),np.median(gradients,axis=0)))
    output['optimizer']['feature_std_floor']=1e-6
    orders=np.concatenate(list(_orders(len(y)))).reshape(-1,128)
    ys=np.random.default_rng(2405).permutation(y)
    weights={}
    prediction={}
    for mode,mean,scale,targets in [('raw',np.zeros_like(mu),np.ones_like(mu),y),
                                   ('centered',mu,np.ones_like(mu),y),('scaled',mu,fitting,y),
                                   ('scaled_shuffled_labels',mu,fitting,ys)]:
        ww,bb,V,c=fit(h,targets,W,b,mean,scale,orders)
        weights[mode+'_kernel']=ww
        weights[mode+'_bias']=bb
        output['variant'][mode]=dict(train=scores(h.astype('f4')@ww+bb,y,x['train__truth']),test={})
        for cohort in ('circle','arbitrary'):
            ref=x[cohort+'__correct__h']@ww+bb
            output['variant'][mode]['test'][cohort]={}
            for cond in CONDITIONS:
                H=x[f'{cohort}__{cond}__h']
                logits=H@ww+bb
                normalized=(H.astype('f8')-mean)/scale@V+c
                prediction[mode,cohort,cond]=logits
                result=scores(logits,ytest,truth)
                result.update(changed(logits,ref))
                result['fold_max_abs_logit_error']=np.abs(normalized-logits).max()
                result['fold_winner_changes']=int((normalized.argmax(1)!=logits.argmax(1)).sum())
                output['variant'][mode]['test'][cohort][cond]=result
    for cohort in ('circle','arbitrary'):
        base=x[f'{cohort}__correct__az']
        output['frozen'][cohort]={}
        for cond in CONDITIONS:
            v=x[f'{cohort}__{cond}__az']
            output['frozen'][cohort][cond]=dict(**scores(v,ytest,truth),**changed(v,base))
        output['pairwise'][cohort]=bootstrap(prediction['scaled',cohort,'correct'],prediction['raw',cohort,'correct'],
                                              truth,x['test_utterance'])
    with R.atomic_output(HERE/'folded-heads.npz','wb') as f:
        np.savez_compressed(f,**weights)
    out=output['variant']
    summary=lambda m:out[m]['test']['circle']['correct']
    scaled,raw,shuffled=map(summary,('scaled','raw','scaled_shuffled_labels'))
    output['primary_criterion_met']=bool(scaled['mae_deg']<raw['mae_deg'] and scaled['nll_nats']<raw['nll_nats']
                                  and output['pairwise']['circle']['ci95_pp'][0]>0 and scaled['hits']>shuffled['hits'])
    output.update(seconds=time.monotonic()-started,head_file_sha256=R.tb.sha256(HERE/'folded-heads.npz'),
                  input_file_sha256=features['file_sha256'],checkpoint_sha256=RECORD['checkpoint_sha256'])
    R.write_json(HERE/'readout.json',output)
    print('primary criterion',output['primary_criterion_met'],output['pairwise'],flush=True)


def _orders(n):
    rng=np.random.default_rng(2404)
    for _ in range(20):
        yield rng.permutation(n)


if __name__=='__main__':
    main()
