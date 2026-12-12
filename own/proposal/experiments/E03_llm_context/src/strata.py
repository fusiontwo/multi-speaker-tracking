"""Matched context effects by roster size, available history, and genuine turn transitions."""
from study import *
dst=out(3);d=aligned();z=pd.read_csv(dst/'predictions.csv',keep_default_na=False)
req={(r['meeting_id'],r['utterance_id']):r for r in json.loads((dst/'blind_requests.json').read_text())}
master=pd.read_csv(ROOT/'common/manifests'/RID/'master_evaluation_only.csv',keep_default_na=False)
cov=[]
for mid,g in d.groupby('meeting_id'):
    raw=master[(master.meeting_id==mid)&(master.duration>0)&(~master.transcript.isin(['','<BA/>']))].sort_values(['start_time','end_time','utterance_id'])
    for r in g.itertuples():
        prev=raw[raw.end_time<=r.start_time];history=req[mid,r.utterance_id]['history']
        cov.append(dict(meeting_id=mid,utterance_id=r.utterance_id,history_count=len(history),turn_change=prev.iloc[-1].speaker_alias!=r.speaker if len(prev) else None,
                        candidates=r.num_speakers,top2_contains=r.speaker in req[mid,r.utterance_id]['sv_candidates']))
cov=pd.DataFrame(cov);csv(cov,dst/'context_diagnostics_scoring_only.csv')
z=z.merge(cov,on=KEY,validate='many_to_one')
rows=[]
for (m,c),g in z.groupby(['model','condition']):
    conditions={'all':np.ones(len(g),bool),'3–4 candidates':g.candidates.between(3,4), '5+ candidates':g.candidates.ge(5),
                '<30 previous turns':g.history_count.lt(30),'30+ previous turns':g.history_count.ge(30),'same previous speaker':g.turn_change.eq(False),'previous turn switched':g.turn_change.eq(True)}
    for label,k in conditions.items():
        t=g[k]
        if t.empty:continue
        err=t.prediction.ne(t.speaker)|t.status.ne('ok')
        rate,lo,hi=cluster(t,err,np.ones(len(t)))
        rows.append(dict(model=m,condition=c,subset=label,n=len(t),meetings=t.meeting_id.nunique(),sae=rate,low=lo,high=hi,avg_tokens=pd.to_numeric(t.tokens,errors='coerce').mean()))
csv(pd.DataFrame(rows),dst/'context_strata.csv')
