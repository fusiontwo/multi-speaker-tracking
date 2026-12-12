"""Score the separately journaled 4B language control when the 30B cannot start safely."""
from study import KEY,aligned,cluster,csv,np,out,pd
from language_results import predictions
checkpoint='4b-control'
def report(i,panel):
    l=predictions(i,checkpoint)
    if not len(l):return
    z=l.merge(panel,on=KEY+['condition'],validate='one_to_one')
    csv(z,out(i)/'qwen4q_matched_predictions.csv')
    metrics=[]
    for (dataset,condition,source),g in z.groupby(['dataset','condition','source']):
        for method,column in [('Qwen4Q','prediction'),('Acoustic','Acoustic'),('Spatial','Spatial')]:
            group=g[g[column].notna()&g[column].ne('')]
            if method=='Qwen4Q':group=g
            if group.empty:continue
            e=group[column].ne(group.speaker)
            if method=='Qwen4Q':e|=group.status.ne('ok')
            er,lo,hi=cluster(group,e,np.ones(len(group)))
            metrics.append(dict(dataset=dataset,condition=condition,source=source,model=method,n=len(group),
                                meetings=group.meeting_id.nunique(),errors=int(e.sum()),sae=er,
                                low=lo if group.meeting_id.nunique()>1 else np.nan,high=hi if group.meeting_id.nunique()>1 else np.nan))
    csv(pd.DataFrame(metrics),out(i)/'qwen4q_control_metrics.csv')
if len(predictions(2,checkpoint)):
    a=pd.read_csv(out(2)/'predictions.csv',dtype={'dose':str}).merge(aligned()[KEY+['speaker']],on=KEY,validate='many_to_one')
    a['condition']=a.axis+'-'+a.dose+'-seed'+a.seed.astype(str);a['dataset']='NOTSOFAR A'
    ext=pd.read_csv(out(2)/'external/scored.csv')
    cols=KEY+['condition','speaker','Spatial','Acoustic','dataset']
    report(2,pd.concat([a[cols],ext[cols]],ignore_index=True))
for i,stem in [(8,'cross'),(1,'C')]:
    if len(predictions(i,checkpoint)):
        z=pd.read_csv(out(8)/('scored_'+stem+'.csv'))
        z.loc[~z.sp_available,'Spatial']=np.nan
        report(i,z.assign(condition='base10')[KEY+['condition','speaker','Spatial','Acoustic','dataset']])
