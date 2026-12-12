"""Compare contexts to their fresh ten-turn control on exactly the same keys and runtime."""
from study import *

dst=out(3)
z=pd.read_csv(dst/'predictions.csv',keep_default_na=False)
original=aligned()
q4=pd.read_csv(ROOT/'llm-only/comparison-30b/results/4b-control/predictions.csv').set_index(KEY)
original['Qwen4Q']=[q4.loc[(r.meeting_id,r.utterance_id),'predicted_speaker'] for r in original.itertuples()]
original['Qwen4Q_ok']=[q4.loc[(r.meeting_id,r.utterance_id),'inference_status']=='ok' for r in original.itertuples()]
contexts=['base10','ctx0','ctx3','ctx20','ctx30','full']
rows=[]
for model,g in z.groupby('model'):
    base=g[g.condition.eq('base10')][KEY+['prediction','status']].rename(columns={'prediction':'control','status':'base_status'})
    complete=(g[g.condition.isin(contexts)].groupby(KEY).condition.nunique()==len(contexts))
    maps={m:assignment(v,model) for m,v in original.groupby('meeting_id')}
    for condition,part in g.groupby('condition'):
        t=part.merge(base,on=KEY,validate='one_to_one')
        if t.empty:continue
        for cohort,split in [('all','all'),('official','eval_set'),('development','dev_set')]:
            x=t if split=='all' else t[t.split.eq(split)]
            if x.empty:continue
            for scope,test in [('pair',x),('all_six_contexts',x[pd.MultiIndex.from_frame(x[KEY]).isin(complete[complete].index)])]:
                if test.empty or (scope=='all_six_contexts' and condition not in contexts):continue
                before=test.control.ne(test.speaker)|test.base_status.ne('ok');after=test.prediction.ne(test.speaker)|test.status.ne('ok')
                delta,lo,hi=cluster(test,after.astype(int)-before.astype(int),np.ones(len(test)))
                fixed_err,flo,fhi=cluster(test,test.duration*after,test.duration)
                mapped_err=np.array([maps[r.meeting_id].get(r.prediction)!=r.speaker or r.status!='ok' for r in test.itertuples()])
                time_err,tl,th=cluster(test,test.duration*mapped_err,test.duration)
                rows.append(dict(model=model,condition=condition,cohort=cohort,panel=scope,n=len(test),meetings=test.meeting_id.nunique(),
                                 seconds=test.duration.sum(),fresh_control_errors=before.sum(),new_errors=after.sum(),recovered=(before&~after).sum(),introduced=(~before&after).sum(),
                                 fresh_control_sae=100*before.mean(),sae=100*after.mean(),delta_pp=delta,low=lo,high=hi,
                                 fixed_ID_time=fixed_err,fixed_low=flo,fixed_high=fhi,archived_complete_meeting_map_time=time_err,map_low=tl,map_high=th))
csv(pd.DataFrame(rows),dst/'fresh_paired_context_metrics.csv')
