import sqlite3
from study import *
dst=out(1);folder=ROOT/'common/manifests'/RID
master=pd.read_csv(folder/'master_evaluation_only.csv',keep_default_na=False).set_index(KEY,verify_integrity=True)
score=pd.read_csv(out(4)/'blind_scores.csv').set_index(KEY);master['linguistic_proxy_binary']=pd.to_numeric(master.linguistic_ambiguity_score,errors='coerce')
master['linguistic_ambiguity_score']=score.entropy.reindex(master.index)
master['linguistic_score_status']=np.where(master.evaluation_status.eq('included'),'archived original and both-encoder replay','causal three-example profile unavailable')
extra=json.loads((folder/'coverage_text_blind.json').read_text())
extra_idx=pd.MultiIndex.from_tuples([(r['meeting_id'],r['utterance_id']) for r in extra],names=KEY)
master.loc[extra_idx,'linguistic_score_status']='awaiting both encoders'
p=dst/'coverage_text_features.sqlite'
if p.is_file():
    with sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True) as db:
        results={}
        for model,m,u,data in db.execute('select * from scores'):results.setdefault((m,u),{})[model]=json.loads(data)
    for k,both in results.items():
        if len(both)<2:continue
        if any(r['status']!='ok' for r in both.values()):
            master.loc[k,'linguistic_score_status']='target exceeds original encoder token limit';continue
        master.loc[k,'linguistic_ambiguity_score']=np.mean([r['entropy'] for r in both.values()])
        master.loc[k,'linguistic_proxy_binary']=int(len(set(both['minilm']['feasible'])&set(both['mpnet']['feasible']))>=2)
        master.loc[k,'linguistic_score_status']='causal profile, including overlapping targets'
sp=json.loads((SOURCES['Spatial']/'enrollment.json').read_text())
for k in extra_idx:
    mid=k[0];who=master.loc[k,'speaker_alias']
    if mid in sp and who in sp[mid]:
        theta=sp[mid][who]['representative_deg'];master.loc[k,'spatial_ambiguity_score']=min(abs((theta-v['representative_deg']+180)%360-180) for s,v in sp[mid].items() if s!=who)
meta=pd.read_csv(dst/'source_meeting_metadata.csv').set_index('meeting_id')
master=master.reset_index()
for col in ['official_recording_seconds','topic','scenario']:master[col]=master.meeting_id.map(meta[col])
csv(master,folder/'master_evaluation_only_v2.csv')
rows=[]
for tag,g in [('all raw',master),('selected A',master[master.evaluation_status.eq('included')]),('excluded',master[master.evaluation_status.ne('included')])]:
    for c in ['linguistic_ambiguity_score','linguistic_proxy_binary','spatial_ambiguity_score','official_recording_seconds']:
        a=pd.to_numeric(g[c],errors='coerce').dropna()
        rows.append(dict(group=tag,variable=c,total=len(g),defined=len(a),mean=a.mean(),median=a.median(),p10=a.quantile(.1),p90=a.quantile(.9)))
csv(pd.DataFrame(rows),dst/'raw_vs_selected_ambiguity.csv')
