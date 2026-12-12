"""Transport small risk models using only score, runner-up margin, and duration shared by all arrays."""
from scipy.optimize import minimize
from scipy.special import expit,softmax
from study import *
dst=out(10);d=aligned();bf=pd.read_csv(dst/'blind_features.csv')
orig=d.merge(bf,on=KEY,validate='one_to_one',suffixes=('','_blind'))
seen=set(orig.meeting_id);data=[]
for label,src,folder in [('external',out(8)/'scored_cross.csv',out(8)),('C',out(8)/'scored_C.csv',out(1)/'protocol_C')]:
    tab=pd.read_csv(src,keep_default_na=False);recs={(r['meeting_id'],r['utterance_id']):r for f in (folder/'audio_predictions').glob('*.json') for r in json.loads(f.read_text())['predictions']}
    for r in tab.itertuples():
        if label=='C' and r.meeting_id in seen:continue
        x=recs[r.meeting_id,r.utterance_id]
        if x['status']!='ok':continue
        score=sorted(x['cosines'].values(),reverse=True);ang=sorted(x['angles'].values());ds='NOTSOFAR C new meetings' if label=='C' else r.dataset
        data.append(dict(dataset=ds,meeting_id=r.meeting_id,utterance_id=r.utterance_id,log_duration=np.log1p(r.duration),v_top=score[0],v_margin=score[0]-score[1],
                         s_nearest=ang[0] if ang else np.nan,s_margin=ang[1]-ang[0] if len(ang)>1 else np.nan,Spatial_err=r.Spatial!=r.speaker,Acoustic_err=r.Acoustic!=r.speaker))
ext=pd.DataFrame(data);held=orig[orig.split=='eval_set'].copy();held['dataset']='NOTSOFAR B'
combined=pd.concat([held[['dataset',*KEY,'log_duration','v_top','v_margin','s_nearest','s_margin','Spatial_err','Acoustic_err']],ext],ignore_index=True)
result=[];config={}
def fit(x,y,penalty):
    xx=np.column_stack([np.ones(len(x)),x])
    def loss(w):
        z=xx@w;q=w.copy();q[0]=0
        return np.logaddexp(0,z).sum()-y@z+penalty*q@q/2,xx.T@(expit(z)-y)+penalty*q
    f=minimize(loss,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B');assert f.success;return f.x
for m,cols in [('Spatial',['log_duration','s_nearest','s_margin']),('Acoustic',['log_duration','v_top','v_margin'])]:
    tr=orig[orig.split=='train_set'];va=orig[orig.split=='dev_set'];mu=tr[cols].mean().values;sd=tr[cols].std(ddof=0).values
    raw=lambda g:(g[cols].to_numpy()-mu)/sd
    w=fit(raw(tr),tr[m+'_err'].astype(float).to_numpy(),1)
    z=raw(va)@w[1:]+w[0];c=fit(z[:,None],va[m+'_err'].astype(float).to_numpy(),.1)
    prob=expit(c[0]+c[1]*(raw(combined)@w[1:]+w[0]));combined[m+'_risk']=prob
    config[m]=dict(features=cols,training_mean=mu,training_sd=sd,coef=w.tolist(),calibration=c.tolist())
    config[m]['training_mean']=mu.tolist();config[m]['training_sd']=sd.tolist()
    for ds,g in combined.dropna(subset=[m+'_risk']).groupby('dataset'):
        err=g[m+'_err'].to_numpy();p=g[m+'_risk'].to_numpy();auc,ap=rank_metrics(err,p)
        group=list(g.reset_index(drop=True).groupby('meeting_id').indices.values());rng=np.random.default_rng(SEED);rep=[]
        for _ in range(1200):
            ix=np.concatenate([group[j] for j in rng.integers(len(group),size=len(group))]);rep.append(rank_metrics(err[ix],p[ix]))
        ci=bounds(np.array(rep)[:,0]);result.append(dict(dataset=ds,model=m,n=len(g),meetings=len(group),errors=err.sum(),auroc=auc,low=ci[0],high=ci[1],auprc=ap,prevalence=err.mean(),brier=np.mean((p-err)**2)))
csv(combined[['dataset',*KEY,'Spatial_risk','Acoustic_risk']],dst/'transported_risk.csv')
csv(pd.DataFrame(result),dst/'transport_metrics.csv');dump(config,dst/'portable_model.json')
