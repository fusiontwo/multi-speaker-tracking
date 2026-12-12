from scipy.optimize import minimize
from scipy.special import expit
from study import *
dst=out(10);d=aligned().merge(pd.read_csv(dst/'blind_features.csv'),on=KEY+['duration'],validate='one_to_one')
# Fixed feature families and L2 penalty; no test-driven model selection.
features={'Language':['words','history_words','history_turns','roster','entropy','agreement','rank_variance','candidate_count'],
'Spatial':['log_duration','roster','s_nearest','s_margin','s_peak','s_peak_gap','s_psr','s_stability','s_coherence','s_ref_stability'],
'Acoustic':['log_duration','roster','v_top','v_margin','v_ref_stability','v_energy_range_db']}
def fit(x,y,penalty):
    x=np.column_stack([np.ones(len(x)),x]); penal=np.r_[0,np.full(x.shape[1]-1,penalty)]
    def loss(theta):
        z=x@theta
        return (np.sum(np.logaddexp(0,z)-y*z)+.5*np.sum(penal*theta**2),x.T@(expit(z)-y)+penal*theta)
    sol=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert sol.success,sol.message
    return sol.x
train=d.split.eq('train_set');dev=d.split.eq('dev_set');test=d.split.eq('eval_set')
assert not set(d[train].meeting_id)&set(d[test].meeting_id) and not set(d[dev].meeting_id)&set(d[test].meeting_id)
result=[];curves=[];bins=[];weights={};score=d[KEY+['split']].copy()
for m in MODELS:
    cols=features.get(m,features['Language']); raw=d[cols].to_numpy(dtype=float); mu=raw[train].mean(0); sd=raw[train].std(0);sd[sd<1e-9]=1;x=(raw-mu)/sd
    y=d[m+'_err'].to_numpy(dtype=float); b=fit(x[train],y[train],1.);z=b[0]+x@b[1:]
    cal=fit(z[dev,None],y[dev],.1);p=expit(cal[0]+z*cal[1]);score[m]=p
    weights[m]=dict(features=cols,mean=mu.tolist(),sd=sd.tolist(),coef=b.tolist(),dev_calibration=cal.tolist())
    # Choose cutoff on dev negatives, evaluate operating FPR and recall separately on test.
    threshold=np.quantile(p[dev & ~y.astype(bool)],.95,method='higher')
    for label,ix in [('dev',dev),('eval',test)]:
        yy=y[ix];pp=p[ix];auc,ap=rank_metrics(yy,pp);ece=0
        for k in range(10):
            mask=(np.minimum((pp*10).astype(int),9)==k)
            if mask.any():
                rate=yy[mask].mean();confidence=pp[mask].mean();ece+=mask.mean()*abs(rate-confidence)
                bins.append(dict(split=label,model=m,bin=k,n=mask.sum(),mean_probability=confidence,error_rate=rate))
        for cov in [.1,.25,.5,.75,.9,1.]:
            sel=np.argsort(pp,kind='stable')[:int(np.ceil(cov*len(pp)))];curves.append(dict(model=m,split=label,coverage=len(sel)/len(pp),risk=yy[sel].mean(),n=len(sel)))
        metrics=dict(model=m,split=label,n=len(yy),meetings=d[ix].meeting_id.nunique(),errors=yy.sum(),auroc=auc,auprc=ap,prevalence=yy.mean(),brier=np.mean((pp-yy)**2),ece=ece,threshold=threshold,fpr=(pp[yy==0]>=threshold).mean(),recall=(pp[yy==1]>=threshold).mean())
        groups=list(d[ix].reset_index(drop=True).groupby('meeting_id').indices.values())
        rng=np.random.default_rng(SEED);samples=[]
        for _ in range(1200):
            idx=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]);samples.append(rank_metrics(yy[idx],pp[idx]))
        for i,name in enumerate(['auroc','auprc']):metrics[name+'_low'],metrics[name+'_high']=bounds(np.array(samples)[:,i])
        result.append(metrics)
csv(pd.DataFrame(result),dst/'metrics.csv');csv(pd.DataFrame(bins),dst/'calibration.csv');csv(pd.DataFrame(curves),dst/'risk_coverage.csv');csv(score,dst/'failure_probabilities.csv');dump(weights,dst/'fitted_models.json')
aliases={split:sorted(g.source_speaker.unique()) for split,g in d.groupby('split')}
dump(dict(split_meetings={k:sorted(g.meeting_id.unique()) for k,g in d.groupby('split')},shared_aliases_train_eval=sorted(set(aliases['train_set'])&set(aliases['eval_set'])),warning='Names are dataset annotation aliases; global identity and unseen-person generalization require an independent identity map.'),dst/'split_audit.json')
dump(dict(status='COMPLETED',expected_samples=len(d),processed_samples=len(d),failed_samples=0,verification_status='Input-only models; train/dev/eval disjoint by meeting, paired raw prediction labels; clustered AUROC/AP uncertainty',blocker='',next_action='Report per-modality discrimination and calibration'),dst/'main_status.json')
