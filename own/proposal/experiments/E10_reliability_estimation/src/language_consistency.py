"""Measure response consistency without labels; use labels only after forming a complete panel."""
from study import *
z=pd.read_csv(out(3)/'predictions.csv',keep_default_na=False);gold=aligned().set_index(KEY)
rows=[];features=[]
for model,g in z.groupby('model'):
    panels={'context_sensitivity':['base10','ctx0','ctx3','ctx20','ctx30','full']}
    if model!='Astra':panels['prompt_sensitivity']=['base10','description','topics','constrained']
    for name,conds in panels.items():
        gg=g[g.condition.isin(conds)].copy();gg['choice']=gg.prediction.where(gg.status.eq('ok'),'(invalid)')
        pp=gg.pivot(index=KEY,columns='condition',values='choice').reindex(columns=conds).dropna()
        for (mid,u),r in pp.iterrows():
            counts=r.value_counts(normalize=True);rr=gold.loc[mid,u]
            features.append(dict(meeting_id=mid,utterance_id=u,model=model,split=rr.split,panel=name,invocations=len(conds),base_prediction=r.base10,distinct_outputs=len(counts),
                                 fraction_agree_base=(r==r.base10).mean(),normalized_entropy=-(counts*np.log(counts)).sum()/np.log(min(rr.num_speakers + int('(invalid)' in counts),len(conds))),wrong=r.base10!=rr.speaker))
f=pd.DataFrame(features);csv(f,out(10)/'observed_language_consistency.csv')
for (m,panel,split),g in f.groupby(['model','panel','split']) if len(f) else []:
    s=1-g.fraction_agree_base.to_numpy();err=g.wrong.to_numpy();auc,ap=rank_metrics(err,s)
    rows.append(dict(model=m,panel=panel,split=split,n=len(g),meetings=g.meeting_id.nunique(),calls_per_target=g.invocations.iloc[0],auroc=auc,auprc=ap,prevalence=err.mean(),all_consistent=int((s==0).sum())))
csv(pd.DataFrame(rows),out(10)/'language_consistency_metrics.csv')
