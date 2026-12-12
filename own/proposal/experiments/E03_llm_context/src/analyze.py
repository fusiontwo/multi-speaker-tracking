import sqlite3
from study import *
dst=out(3);d=aligned()
q4=pd.read_csv(ROOT/'llm-only/comparison-30b/results/4b-control/predictions.csv')
q4=q4.set_index(KEY,verify_integrity=True).reindex(pd.MultiIndex.from_frame(d[KEY]))
assert q4.predicted_speaker.notna().all()
d['Qwen4Q']=q4.predicted_speaker.to_numpy(); d['Qwen4Q_ok']=q4.inference_status.eq('ok').to_numpy()
data=[]
for model,source in [('Qwen','30b'),('Qwen4Q','4b-control')]:
    file=dst/(source+'.sqlite')
    if not file.exists():continue
    db=sqlite3.connect('file:'+str(file)+'?mode=ro',uri=True)
    for c,mid,u,v in db.execute('select condition,meeting_id,utterance_id,result from records'):
        r=json.loads(v);data.append(dict(condition=c,model=model,meeting_id=mid,utterance_id=u,prediction=r['prediction'],status=r['status'],tokens=r['tokens'],roster=r['candidates'],elapsed=r['elapsed']))
    db.close()
for f in sorted((dst/'astra_context').glob('*.json')):
    r=json.loads(f.read_text());data.append(dict(condition=r['condition'],model='Astra',meeting_id=r['meeting_id'],utterance_id=r['utterance_id'],prediction=r['predicted_speaker'],status=r['inference_status'],tokens=(r.get('token_usage') or {}).get('inputTokens'),roster=None,elapsed=r['inference_time']))
z=pd.DataFrame(data).merge(d[KEY+['speaker','duration','split','num_speakers','Qwen','Qwen4Q','Astra','Qwen_ok','Qwen4Q_ok','Astra_ok']],on=KEY,validate='many_to_one')
csv(z.drop(columns='roster'),dst/'predictions.csv')
rows=[]
archived_maps={m:{mid:assignment(full,m) for mid,full in d.groupby('meeting_id')} for m in ['Qwen','Astra','Qwen4Q']}
full_counts=d.groupby('meeting_id').size()
for (c,m),g in z.groupby(['condition','model']):
    for split,t in [('all',g),('official_eval',g[g.split=='eval_set'])]:
        if t.empty:continue
        error=t.prediction.ne(t.speaker)|t.status.ne('ok');before=t[m].ne(t.speaker)|~t[m+'_ok'];rr,lo,hi=cluster(t,error,np.ones(len(t)));diff,dl,dh=cluster(t,error.astype(int)-before.astype(int),np.ones(len(t)))
        t=t.assign(H=t.prediction,H_ok=t.status.eq('ok'));der=sum(x.loc[~mapped(x,'H'),'duration'].sum() for _,x in t.groupby('meeting_id'))
        complete=all(len(x)==full_counts[mid] for mid,x in t.groupby('meeting_id'))
        archived_time=100*sum(r.duration for r in t.itertuples() if r.status!='ok' or archived_maps[m][r.meeting_id].get(r.prediction)!=r.speaker)/t.duration.sum()
        rows.append(dict(condition=c,model=m,split=split,n=len(t),meetings=t.meeting_id.nunique(),sae=rr,low=lo,high=hi,der=100*der/t.duration.sum() if complete else np.nan,subset_refit_der=100*der/t.duration.sum(),archived_meeting_map_time_error=archived_time,fixed_id_time_error=100*t.loc[error,'duration'].sum()/t.duration.sum(),base_on_same_keys=100*before.mean(),delta_pp=diff,low_delta=dl,high_delta=dh,agreement_with_old=t.prediction.eq(t[m]).mean(),avg_tokens=t.tokens.mean(),p95_tokens=t.tokens.quantile(.95),invalid=t.status.ne('ok').sum(),candidate_truth_coverage=np.mean([s in rc for s,rc in zip(t.speaker,t.roster)]) if c=='sv_top2' else np.nan))
csv(pd.DataFrame(rows),dst/'condition_metrics.csv')
# Common-target table across all context lengths to avoid comparing differing prefixes.
raw=[]
for m,g in z[z.condition.isin(['base10','ctx0','ctx3','ctx20','ctx30','full'])].groupby('model'):
    pivot=g.pivot(index=KEY,columns='condition',values='prediction')
    if len(pivot.columns)!=6:continue
    common=pivot.dropna(how='any')
    gr=g.set_index(KEY);gr=gr[gr.index.isin(common.index)].reset_index()
    for c,t in gr.groupby('condition'):
        er=t.prediction.ne(t.speaker)|t.status.ne('ok')
        rr,lo,hi=cluster(t,er,np.ones(len(t)));raw.append(dict(model=m,condition=c,n=len(t),meetings=t.meeting_id.nunique(),sae=rr,low=lo,high=hi))
csv(pd.DataFrame(raw),dst/'common_targets.csv')
dump(dict(status='PARTIAL',expected_samples=len(d),processed_samples=z[KEY].drop_duplicates().shape[0],failed_samples=int(z.status.ne('ok').sum()),verification_status='Exact manifest keys and candidate coverage; paired comparisons restricted to same targets; condition counts in condition_metrics.csv',blocker='',next_action='Continue journals to deadline and report remaining condition counts'),dst/'analyze_status.json')
