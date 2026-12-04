"""Freeze on NOTSOFAR development and apply unchanged on new arrays/previously excluded meetings."""
from scipy.special import softmax
from study import *
dst=out(11);cfg=json.loads((dst/'policy_config.json').read_text())
seen=set(aligned().meeting_id);rows=[]
file=out(10)/'transported_risk.csv';risk=pd.read_csv(file).set_index(KEY) if file.is_file() else None
for name,folder,scored in [('AMI',out(8),'cross'),('NOTSOFAR C',out(1)/'protocol_C','C')]:
    table=pd.read_csv(out(8)/('scored_'+scored+'.csv'),keep_default_na=False)
    records={ (r['meeting_id'],r['utterance_id']):r for p in (folder/'audio_predictions').glob('*.json') for r in json.loads(p.read_text())['predictions']}
    for r in table.itertuples():
        if not r.sp_available or (name=='NOTSOFAR C' and r.meeting_id in seen):continue
        x=records[r.meeting_id,r.utterance_id];p={'Spatial':r.Spatial,'Acoustic':r.Acoustic,'Duration selector':r.Spatial if r.duration<=cfg['duration_threshold'] else r.Acoustic}
        if x['status']=='ok':
            roster=sorted(x['cosines']);voice=softmax([x['cosines'][s]/cfg['voice_temp'] for s in roster]);sp=softmax([-x['angles'][s]/cfg['spatial_temp'] for s in roster])
            for policy,w in [('SV uniform',.5),('SV fixed',cfg['fixed_spatial_weight'])]:
                p[policy]=roster[np.argmax(w*sp+(1-w)*voice)]
            if risk is not None and (r.meeting_id,r.utterance_id) in risk.index:
                v=risk.loc[(r.meeting_id,r.utterance_id)]
                weights=np.maximum(1-np.array([v.Spatial_risk,v.Acoustic_risk]),1e-6);weights/=weights.sum()
                p['Portable risk-weighted SV']=roster[np.argmax(weights[0]*sp+weights[1]*voice)]
                p['Portable risk selector']=r.Spatial if v.Spatial_risk<v.Acoustic_risk else r.Acoustic
        else:p.update({'SV uniform':'','SV fixed':''})
        for policy,pred in p.items():
            rows.append(dict(dataset=name,meeting_id=r.meeting_id,utterance_id=r.utterance_id,duration=r.duration,speaker=r.speaker,policy=policy,prediction=pred,acoustic=r.Acoustic))
z=pd.DataFrame(rows);csv(z,dst/'external_policy_predictions.csv');result=[]
for (ds,policy),g in z.groupby(['dataset','policy']):
    err=g.prediction.ne(g.speaker);ref=g.acoustic.ne(g.speaker)
    rate,lo,hi=cluster(g,err,np.ones(len(g)));delta,dl,dh=cluster(g,ref.astype(int)-err.astype(int),np.ones(len(g)))
    q=g.assign(H=g.prediction,H_ok=g.prediction.ne(''));loss=sum(t.loc[~mapped(t,'H'),'duration'].sum() for _,t in q.groupby('meeting_id'))
    result.append(dict(dataset=ds,policy=policy,n=len(g),meetings=g.meeting_id.nunique(),sae=rate,low=lo,high=hi,der=100*loss/g.duration.sum(),
                       recovered=(ref&~err).sum(),introduced=(~ref&err).sum(),net_pp=delta,net_low=dl,net_high=dh))
csv(pd.DataFrame(result),dst/'external_policy_metrics.csv')
