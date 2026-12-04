"""Distinguish first-step model likelihoods from text similarity and service confidence."""
import sqlite3
from study import *
from scipy.optimize import minimize
from scipy.special import expit
dst=out(10);d=aligned().set_index(KEY);rows=[]
for name,src in [('Qwen','30b'),('Qwen4Q','4b-control')]:
    path=out(3)/(src+'.sqlite')
    if not path.is_file():continue
    with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
        if not db.execute("select 1 from sqlite_master where name='token_scores'").fetchone():continue
        for m,u,h,raw in db.execute('select * from token_scores'):
            r=json.loads(raw);z=d.loc[m,u];record=dict(model=name,meeting_id=m,utterance_id=u,split=z.split,complete=r['complete'],response=r.get('response','').strip(),truth=z.speaker)
            if r['complete']:
                ids=sorted(r['probabilities']);p=np.array([r['probabilities'][k] for k in ids]);total=p.sum();p=p/total
                if len(p)>1:
                    ps=np.sort(p);record.update(top=p.max(),margin=ps[-1]-ps[-2],entropy=-np.sum(p*np.log(np.maximum(p,1e-100)))/np.log(len(p)),roster_mass=total,
                                                candidate_probabilities=json.dumps(dict(zip(ids,p))),error=record['response']!=z.speaker)
            rows.append(record)
if not rows:raise SystemExit(0)
g=pd.DataFrame(rows);csv(g,dst/'language_token_scores.csv');metrics=[]
for model,t in g.groupby('model'):
    t=t[t.complete].copy()
    if not len(t):continue
    for feat in ['top','margin','entropy','roster_mass']:
        sign=1 if feat=='entropy' else -1
        cal=t[t.split=='dev_set'];test=t[t.split=='eval_set']
        if not len(test):continue
        s=sign*test[feat].to_numpy();err=test.error.to_numpy().astype(float);auc,ap=rank_metrics(err,s);rec=dict(model=model,feature=feat,n=len(test),meetings=test.meeting_id.nunique(),dev_n=len(cal),auroc=auc,auprc=ap,prevalence=err.mean())
        if len(set(err))>1:
            rng=np.random.default_rng(SEED);groups=list(test.reset_index(drop=True).groupby('meeting_id').indices.values());stats=[]
            for _ in range(1200):
                ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]);stats.append(rank_metrics(err[ix],s[ix]))
            for j,key in enumerate(['auroc','auprc']):rec[key+'_low'],rec[key+'_high']=bounds(np.array(stats)[:,j])
        if len(cal)>=10 and cal.error.nunique()>1:
            x=sign*cal[feat].to_numpy();y=cal.error.to_numpy().astype(float)
            def loss(w):
                z=w[0]+w[1]*x
                return (np.logaddexp(0,z)-y*z).sum()+.05*(w*w).sum()
            sol=minimize(loss,np.zeros(2));pred=expit(sol.x[0]+sol.x[1]*s)
            rec.update(brier=np.mean((pred-err)**2),intercept=sol.x[0],slope=sol.x[1])
        metrics.append(rec)
csv(pd.DataFrame(metrics),dst/'language_token_reliability.csv')
